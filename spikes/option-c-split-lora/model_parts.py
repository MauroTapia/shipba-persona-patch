"""Toy Llama-style causal LM with LoRA, runnable unsplit or split at layer K.

Architecture (pre-norm, like Llama/Qwen2, small sizes):

    tok_emb + pos_emb  ->  N x [RMSNorm -> causal MHA (q,k,v,o) -> +res
                                RMSNorm -> SwiGLU MLP (gate,up,down) -> +res]
                       ->  RMSNorm -> lm_head -> cross-entropy

Every projection in a block is a ``LoRALinear``: frozen base ``W`` (out, in)
plus trainable ``lora_A`` (r, in) and ``lora_B`` (out, r), PEFT layout,
``y = x W^T + scale * (x A^T) B^T`` with ``scale = alpha / r``.

Deterministic init: each module draws from its own ``torch.Generator``
seeded from ``(seed, module_id)``. Stage0 on one machine and Stage1 on
another build their halves independently and still hold exactly the bytes
a single-node model would hold. No weight file has to travel.

Parameter names use the global layer index (``layers.7.attn.q_proj...``) in
every mode, so split and single-node gradients can be compared by name.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class ToyConfig:
    vocab_size: int = 64
    d_model: int = 32
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 64
    max_seq: int = 32
    lora_r: int = 4
    lora_alpha: float = 8.0
    # PEFT inits B to zero, which makes dL/dA exactly 0 at step 0 and the
    # parity test trivially green for A. Tests use a small nonzero std.
    lora_b_init_std: float = 0.0
    lora_targets: tuple[str, ...] = field(default=ATTN_TARGETS + MLP_TARGETS)
    seed: int = 1234

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def fingerprint(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def _gen(cfg: ToyConfig, module_id: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(cfg.seed * 1_000_003 + module_id)
    return g


class LoRALinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, r: int, alpha: float, g: torch.Generator, b_std: float, lora: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim, generator=g) / math.sqrt(in_dim), requires_grad=False)
        self.scale = alpha / r if lora else 0.0
        if lora:
            # kaiming-uniform-like A, as in PEFT; B zero (or small, for tests)
            bound = 1.0 / math.sqrt(in_dim)
            self.lora_A = nn.Parameter((torch.rand(r, in_dim, generator=g) * 2 - 1) * bound)
            self.lora_B = nn.Parameter(torch.randn(out_dim, r, generator=g) * b_std)
        else:
            self.lora_A = None
            self.lora_B = None

    @classmethod
    def wrap(cls, base: nn.Linear, r: int, alpha: float, g: torch.Generator, b_std: float) -> "LoRALinear":
        """Wrap an existing (e.g. Hugging Face) nn.Linear, keeping its weight and bias frozen."""
        self = cls.__new__(cls)
        nn.Module.__init__(self)
        self.weight = nn.Parameter(base.weight.detach(), requires_grad=False)
        self.bias = None if base.bias is None else nn.Parameter(base.bias.detach(), requires_grad=False)
        self.scale = alpha / r
        dev, dt = base.weight.device, torch.float32
        bound = 1.0 / math.sqrt(base.in_features)
        self.lora_A = nn.Parameter(((torch.rand(r, base.in_features, generator=g) * 2 - 1) * bound).to(dev, dt))
        self.lora_B = nn.Parameter((torch.randn(base.out_features, r, generator=g) * b_std).to(dev, dt))
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, getattr(self, "bias", None))
        if self.lora_A is not None:
            xa = x.to(self.lora_A.dtype)
            y = y + (self.scale * F.linear(F.linear(xa, self.lora_A), self.lora_B)).to(y.dtype)
        return y


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d), requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, cfg: ToyConfig, layer_idx: int):
        super().__init__()
        g = _gen(cfg, 100 + layer_idx)
        d, f = cfg.d_model, cfg.d_ff
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim

        def lin(name: str, i: int, o: int) -> LoRALinear:
            return LoRALinear(i, o, cfg.lora_r, cfg.lora_alpha, g, cfg.lora_b_init_std, lora=name in cfg.lora_targets)

        self.norm1 = RMSNorm(d)
        self.q_proj = lin("q_proj", d, d)
        self.k_proj = lin("k_proj", d, d)
        self.v_proj = lin("v_proj", d, d)
        self.o_proj = lin("o_proj", d, d)
        self.norm2 = RMSNorm(d)
        self.gate_proj = lin("gate_proj", d, f)
        self.up_proj = lin("up_proj", d, f)
        self.down_proj = lin("down_proj", f, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)

        def heads(z: torch.Tensor) -> torch.Tensor:
            return z.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        q, k, v = heads(self.q_proj(h)), heads(self.k_proj(h)), heads(self.v_proj(h))
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        o = (att @ v).transpose(1, 2).reshape(b, t, d)
        x = x + self.o_proj(o)
        h = self.norm2(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class Embed(nn.Module):
    def __init__(self, cfg: ToyConfig):
        super().__init__()
        g = _gen(cfg, 1)
        self.tok = nn.Parameter(torch.randn(cfg.vocab_size, cfg.d_model, generator=g) * 0.5, requires_grad=False)
        self.pos = nn.Parameter(torch.randn(cfg.max_seq, cfg.d_model, generator=g) * 0.1, requires_grad=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.tok[ids] + self.pos[: ids.shape[1]]


class Head(nn.Module):
    def __init__(self, cfg: ToyConfig):
        super().__init__()
        g = _gen(cfg, 2)
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Parameter(torch.randn(cfg.vocab_size, cfg.d_model, generator=g) / math.sqrt(cfg.d_model), requires_grad=False)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = F.linear(self.norm(x), self.lm_head)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1))


class Stage0(nn.Module):
    """Embedding + layers [0, K). Output is H_K, shape (B, T, D)."""

    def __init__(self, cfg: ToyConfig, k: int):
        super().__init__()
        if not 0 < k < cfg.n_layers:
            raise ValueError(f"split K must be in [1, {cfg.n_layers - 1}], got {k}")
        self.cfg, self.k = cfg, k
        self.embed = Embed(cfg)
        self.layers = nn.ModuleDict({str(i): Block(cfg, i) for i in range(k)})

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids)
        for i in range(self.k):
            x = self.layers[str(i)](x)
        return x


class Stage1(nn.Module):
    """Layers [K, N) + final norm + lm_head + loss. Input is H_K."""

    def __init__(self, cfg: ToyConfig, k: int):
        super().__init__()
        if not 0 < k < cfg.n_layers:
            raise ValueError(f"split K must be in [1, {cfg.n_layers - 1}], got {k}")
        self.cfg, self.k = cfg, k
        self.layers = nn.ModuleDict({str(i): Block(cfg, i) for i in range(k, cfg.n_layers)})
        self.head = Head(cfg)

    def forward(self, h: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        for i in range(self.k, self.cfg.n_layers):
            h = self.layers[str(i)](h)
        return self.head(h, labels)


class FullModel(nn.Module):
    """Single-node reference: the same modules, no cut."""

    def __init__(self, cfg: ToyConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = Embed(cfg)
        self.layers = nn.ModuleDict({str(i): Block(cfg, i) for i in range(cfg.n_layers)})
        self.head = Head(cfg)

    def forward(self, ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids)
        for i in range(self.cfg.n_layers):
            x = self.layers[str(i)](x)
        return self.head(x, labels)


def lora_params(module: nn.Module) -> dict[str, nn.Parameter]:
    return {n: p for n, p in module.named_parameters() if p.requires_grad}


def param_counts(module: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in module.parameters())
    train = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"total": total, "trainable": train, "frozen": total - train}


def make_optimizer(params, lr: float, weight_decay: float = 0.0) -> torch.optim.Optimizer:
    # foreach=False: plain per-tensor loop, same arithmetic on both sides of the cut
    return torch.optim.AdamW(list(params), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay, foreach=False)


def make_batch(cfg: ToyConfig, batch: int, seq: int, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic learnable toy data: arithmetic sequences mod vocab.

    Each row is ``start, start+stride, start+2*stride, ...`` (mod V); the label
    is the next token. Same (seed, step) -> same batch on every machine.
    """
    g = torch.Generator()
    g.manual_seed(cfg.seed * 7919 + step)
    start = torch.randint(0, cfg.vocab_size, (batch, 1), generator=g)
    stride = torch.randint(1, 4, (batch, 1), generator=g)
    pos = torch.arange(seq + 1).unsqueeze(0)
    toks = (start + stride * pos) % cfg.vocab_size
    return toks[:, :-1].contiguous(), toks[:, 1:].contiguous()


def add_model_args(p: argparse.ArgumentParser) -> None:
    d = ToyConfig()
    p.add_argument("--vocab-size", type=int, default=d.vocab_size)
    p.add_argument("--d-model", type=int, default=d.d_model)
    p.add_argument("--n-layers", type=int, default=d.n_layers)
    p.add_argument("--n-heads", type=int, default=d.n_heads)
    p.add_argument("--d-ff", type=int, default=d.d_ff)
    p.add_argument("--max-seq", type=int, default=d.max_seq)
    p.add_argument("--lora-r", type=int, default=d.lora_r)
    p.add_argument("--lora-alpha", type=float, default=d.lora_alpha)
    p.add_argument("--lora-b-init-std", type=float, default=d.lora_b_init_std)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--split-k", type=int, default=None, help="cut after layer K-1 (default n_layers // 2)")
    p.add_argument("--grad-ckpt", action="store_true", help="backend=hf: per-layer gradient checkpointing")


def config_from_args(a: argparse.Namespace) -> ToyConfig:
    return ToyConfig(
        vocab_size=a.vocab_size,
        d_model=a.d_model,
        n_layers=a.n_layers,
        n_heads=a.n_heads,
        d_ff=a.d_ff,
        max_seq=a.max_seq,
        lora_r=a.lora_r,
        lora_alpha=a.lora_alpha,
        lora_b_init_std=a.lora_b_init_std,
        seed=a.seed,
    )
