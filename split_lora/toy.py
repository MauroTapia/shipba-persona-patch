"""Deterministic toy Llama-like causal LM, shared by the torch and MLX backends.

Pre-norm blocks (RMSNorm -> causal MHA q,k,v,o -> +res; RMSNorm -> SwiGLU
gate,up,down -> +res), learned positions, final RMSNorm + lm_head.

All weights come from numpy generators seeded by ``(seed, module)``, so any
machine and any backend builds exactly the bytes of its own layer slice
without receiving weights. LoRA factors are seeded by their canonical name
(``layers.{i}.{proj}.lora_A``) for the same reason.
"""

from __future__ import annotations

import hashlib
import json
import math
import zlib
from dataclasses import asdict, dataclass

import numpy as np

PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class ToyConfig:
    vocab_size: int = 64
    d_model: int = 32
    n_layers: int = 6
    n_heads: int = 4
    d_ff: int = 64
    max_seq: int = 64
    seed: int = 1234

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]

    def proj_shape(self, name: str) -> tuple[int, int]:
        """(out, in) of a projection."""
        d, f = self.d_model, self.d_ff
        return {"gate_proj": (f, d), "up_proj": (f, d), "down_proj": (d, f)}.get(name, (d, d))


def _rng(seed: int, module_id: int) -> np.random.Generator:
    return np.random.default_rng(seed * 1_000_003 + module_id)


def embed_weights(cfg: ToyConfig) -> dict[str, np.ndarray]:
    g = _rng(cfg.seed, 1)
    return {
        "embed.tok": (g.standard_normal((cfg.vocab_size, cfg.d_model)) * 0.5).astype(np.float32),
        "embed.pos": (g.standard_normal((cfg.max_seq, cfg.d_model)) * 0.1).astype(np.float32),
    }


def head_weights(cfg: ToyConfig) -> dict[str, np.ndarray]:
    g = _rng(cfg.seed, 2)
    return {
        "norm.weight": np.ones(cfg.d_model, np.float32),
        "lm_head.weight": (g.standard_normal((cfg.vocab_size, cfg.d_model)) / math.sqrt(cfg.d_model)).astype(np.float32),
    }


def layer_weights(cfg: ToyConfig, i: int) -> dict[str, np.ndarray]:
    g = _rng(cfg.seed, 100 + i)
    out = {f"layers.{i}.norm1.weight": np.ones(cfg.d_model, np.float32), f"layers.{i}.norm2.weight": np.ones(cfg.d_model, np.float32)}
    for name in PROJ:
        o, n = cfg.proj_shape(name)
        out[f"layers.{i}.{name}.weight"] = (g.standard_normal((o, n)) / math.sqrt(n)).astype(np.float32)
    return out


def stage_weights(cfg: ToyConfig, a: int, b: int) -> dict[str, np.ndarray]:
    w: dict[str, np.ndarray] = {}
    if a == 0:
        w.update(embed_weights(cfg))
    for i in range(a, b):
        w.update(layer_weights(cfg, i))
    if b == cfg.n_layers:
        w.update(head_weights(cfg))
    return w


def lora_init(name: str, out_dim: int, in_dim: int, r: int, seed: int, b_std: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """PEFT layout: A (r, in) kaiming-uniform-like, B (out, r) zero (or small for tests).

    ``name`` is the canonical module name, e.g. ``layers.7.self_attn.q_proj``.
    """
    g = np.random.default_rng(seed * 7_919 + zlib.crc32(name.encode()))
    bound = 1.0 / math.sqrt(in_dim)
    a = ((g.random((r, in_dim)) * 2 - 1) * bound).astype(np.float32)
    b = (g.standard_normal((out_dim, r)) * b_std).astype(np.float32)
    return a, b


def make_batch(cfg: ToyConfig, batch: int, seq: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Learnable toy data: arithmetic sequences mod vocab. Labels are pre-shifted."""
    g = np.random.default_rng(cfg.seed * 7_919 + 17 + step)
    start = g.integers(0, cfg.vocab_size, (batch, 1))
    stride = g.integers(1, 4, (batch, 1))
    toks = (start + stride * np.arange(seq + 1)[None]) % cfg.vocab_size
    return toks[:, :-1].astype(np.int64), toks[:, 1:].astype(np.int64)


def config_from_dict(d: dict) -> ToyConfig:
    fields = ToyConfig.__dataclass_fields__
    return ToyConfig(**{k: v for k, v in d.items() if k in fields})
