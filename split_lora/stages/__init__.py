"""Segment factory: pick backend (torch | mlx) and model source (toy | local dir | HF repo)."""

from __future__ import annotations

import importlib.util
import json
import platform
import sys
from pathlib import Path

from .. import toy
from .base import Segment, SegmentSpec, cosine_lr, parse_layers

__all__ = ["Segment", "SegmentSpec", "build_segment", "cosine_lr", "default_backend", "parse_layers", "resolve_model"]


def default_backend() -> str:
    if platform.system() == "Darwin" and platform.machine() == "arm64" and importlib.util.find_spec("mlx") is not None:
        return "mlx"
    return "torch"


def resolve_model(model: str, a: int, b: int, quiet: bool = False) -> Path:
    """Local directory as-is; otherwise a HF repo id, fetched (layers a:b only) into the cache."""
    p = Path(model).expanduser()
    if p.is_dir():
        return p
    if model.startswith((".", "/", "~")):
        raise FileNotFoundError(f"model directory {model} does not exist")
    from .. import fetch

    out = fetch.default_dir(model, a, b)
    marker = out / "split_lora_fetch.json"
    if marker.exists() and json.loads(marker.read_text()).get("layers") == [a, b]:
        if (out / ".split_lora" / f"stage_{a}_{b}" / "DONE").exists():
            return out
        idx = json.loads((out / "model.safetensors.index.json").read_text())
        if all((out / f).exists() for f in set(idx["weight_map"].values())):
            return out
    if not quiet:
        print(f"[split-lora] fetching layers {a}:{b} of {model} into {out} (HTTP Range, only this slice)", file=sys.stderr, flush=True)
    fetch.fetch(fetch.Source(model), a, b, out)
    return out


def build_segment(
    backend: str,
    layers: tuple[int, int],
    model: str | None = None,
    toy_cfg: toy.ToyConfig | None = None,
    lora_r: int | None = None,
    lora_alpha: float | None = None,
    lr: float | None = None,
    grad_ckpt: bool = True,
    lora_b_std: float = 0.0,
    seed: int = 1234,
    device: str = "auto",
    dtype: str = "auto",
    quant: str = "auto",
    targets: tuple[str, ...] | None = None,
) -> Segment:
    a, b = layers
    if toy_cfg is not None:
        kw = dict(lora_r=lora_r or 4, lora_alpha=lora_alpha or 8.0, lora_b_std=lora_b_std, lr=lr if lr is not None else 1e-2)
        if backend == "mlx":
            from .mlx_backend import ToyMLXSegment

            return ToyMLXSegment(toy_cfg, a, b, grad_ckpt=grad_ckpt, **kw)
        from .torch_backend import ToyTorchSegment

        return ToyTorchSegment(toy_cfg, a, b, grad_ckpt=grad_ckpt, **kw)
    if not model:
        raise ValueError("pass --model PATH_OR_REPO or --toy")
    path = resolve_model(model, a, b)
    kw = dict(lora_r=lora_r or 16, lora_alpha=lora_alpha or 32.0, lr=lr if lr is not None else 2e-4, seed=seed, lora_b_std=lora_b_std, grad_ckpt=grad_ckpt)
    if backend == "mlx":
        from .mlx_backend import MLX_TARGETS, MLXLMSegment

        return MLXLMSegment(path, a, b, targets=targets or MLX_TARGETS, **kw)
    from .torch_backend import HF_TARGETS, HFTorchSegment

    return HFTorchSegment(path, a, b, targets=targets or HF_TARGETS, device=device, dtype=dtype, quant=quant, **kw)
