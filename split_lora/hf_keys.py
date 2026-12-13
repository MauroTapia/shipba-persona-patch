"""Which checkpoint tensors belong to which layer slice (shared by fetch and the loaders).

Handles the three key layouts seen in practice:

    model.layers.7.self_attn.q_proj.weight                  (Llama, Qwen2/3)
    model.language_model.layers.7.linear_attn.in_proj_qkv.weight   (Qwen3.5/3.8 HF)
    language_model.model.layers.7.self_attn.q_proj.scales   (mlx-community)

Vision towers, MTP heads and anything else outside the text decoder are skipped.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_P = r"^(?:model\.)?(?:language_model\.)?(?:model\.)?"
RE_LAYER = re.compile(_P + r"layers\.(\d+)\.(.+)$")
RE_EMBED = re.compile(_P + r"embed_tokens\.(.+)$")
RE_NORM = re.compile(_P + r"norm\.(.+)$")
RE_HEAD = re.compile(r"^(?:model\.)?(?:language_model\.)?lm_head\.(.+)$")
SKIP = ("visual", "vision", "mtp", "audio", "multi_modal_projector")


def classify(key: str) -> tuple:
    """-> ("layer", i, rest) | ("embed", rest) | ("norm", rest) | ("lm_head", rest) | ("skip",)."""
    if any(s in key.split(".")[:3] or key.startswith(s) for s in SKIP):
        return ("skip",)
    m = RE_LAYER.match(key)
    if m:
        return ("layer", int(m.group(1)), m.group(2))
    m = RE_EMBED.match(key)
    if m:
        return ("embed", m.group(1))
    m = RE_HEAD.match(key)
    if m:
        return ("lm_head", m.group(1))
    m = RE_NORM.match(key)
    if m:
        return ("norm", m.group(1))
    return ("skip",)


def text_config(cfg: dict) -> dict:
    return cfg.get("text_config", cfg)


def num_layers(cfg: dict) -> int:
    return int(text_config(cfg)["num_hidden_layers"])


def is_tied(cfg: dict) -> bool:
    tc = text_config(cfg)
    return bool(cfg.get("tie_word_embeddings", tc.get("tie_word_embeddings", False)))


def needed(key: str, a: int, b: int, n: int, tied: bool) -> bool:
    c = classify(key)
    kind = c[0]
    if kind == "layer":
        return a <= c[1] < b
    if kind == "embed":
        return a == 0 or (b == n and tied)
    if kind in ("norm", "lm_head"):
        return b == n
    return False


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def config_fingerprint(cfg: dict) -> str:
    """Stable across the bf16 HF repo and its MLX 4-bit conversion (same architecture)."""
    import hashlib

    tc = text_config(cfg)
    keys = ("num_hidden_layers", "hidden_size", "vocab_size", "intermediate_size", "num_attention_heads")
    return hashlib.sha256(json.dumps([tc.get(k) for k in keys]).encode()).hexdigest()[:16]
