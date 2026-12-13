"""Backend-agnostic contract for one contiguous slice of layers ("segment").

A segment owns layers ``[a, b)`` of an ``n_layers`` model, plus the embedding
if ``a == 0`` and the final norm + lm_head if ``b == n_layers``. It owns its
LoRA factors and its AdamW state. Nothing else crosses machines except
numpy arrays at the boundary:

    first:   ids (B,T) int  -> H_b (B,T,D)
    middle:  H_a            -> H_b
    last:    H_a, labels    -> loss, dL/dH_a

Labels are pre-shifted (``labels[t]`` is the target for position ``t``);
``-100`` is ignored. The loss is the mean over supervised positions.

Gradient accumulation: each micro-batch backward is scaled by
``loss_scale`` (``1/grad_accum``) and accumulates into the LoRA grads.
``step()`` applies AdamW once and zeroes the grads.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

IGNORE = -100


@dataclass
class SegmentSpec:
    a: int
    b: int
    n_layers: int
    lora_r: int = 8
    lora_alpha: float = 16.0
    seed: int = 1234
    lora_b_std: float = 0.0
    targets: tuple[str, ...] = ()
    model_id: str = "toy"
    fingerprint: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_first(self) -> bool:
        return self.a == 0

    @property
    def is_last(self) -> bool:
        return self.b == self.n_layers

    def validate(self) -> None:
        if not 0 <= self.a < self.b <= self.n_layers:
            raise ValueError(f"layers {self.a}:{self.b} invalid for a {self.n_layers}-layer model (need 0 <= A < B <= {self.n_layers})")


def parse_layers(s: str) -> tuple[int, int]:
    try:
        a, b = (int(x) for x in s.split(":"))
    except ValueError as exc:
        raise ValueError(f"--layers must look like A:B (e.g. 0:21), got {s!r}") from exc
    return a, b


class Segment(ABC):
    spec: SegmentSpec
    backend: str = "?"

    # ---- training -------------------------------------------------------
    @abstractmethod
    def forward_train(self, x: np.ndarray) -> tuple[np.ndarray, Any]:
        """Run this slice; return (H_b as float32 numpy, ctx for backward)."""

    @abstractmethod
    def backward(self, ctx: Any, g_out: np.ndarray, loss_scale: float = 1.0) -> np.ndarray | None:
        """Accumulate LoRA grads from dL/dH_b (already scaled); return dL/dH_a (None if first).

        ``g_out`` is d(loss_scale * loss)/dH_b; ``loss_scale`` is informative only.
        """

    @abstractmethod
    def loss_backward(self, x: np.ndarray, labels: np.ndarray, loss_scale: float = 1.0) -> tuple[float, np.ndarray | None]:
        """Last segment: forward + loss + backward. Returns (loss, d(scale*loss)/dH_a)."""

    @abstractmethod
    def eval_loss(self, x: np.ndarray, labels: np.ndarray) -> float: ...

    @abstractmethod
    def step(self, lr: float | None = None) -> bool:
        """AdamW step over accumulated grads, then zero them. False if skipped (non-finite)."""

    @abstractmethod
    def zero_grad(self) -> None: ...

    def mark_bad(self) -> None:
        """Downstream reported a non-finite micro-step; skip the next step()."""
        self._bad = True

    # ---- inference -------------------------------------------------------
    @abstractmethod
    def infer(self, x: np.ndarray, sid: str | None = None, op: str = "full") -> np.ndarray:
        """No-grad forward. op: 'full' (no cache), 'start' (new cache), 'next' (append).

        Returns H_b, or for the last segment the logits at the final position (B, V).
        """

    @abstractmethod
    def end_session(self, sid: str) -> None: ...

    # ---- adapters --------------------------------------------------------
    @abstractmethod
    def lora_state(self) -> dict[str, np.ndarray]:
        """Canonical name -> float32 array (``layers.{global}.<path>.lora_A|B``)."""

    @abstractmethod
    def load_lora_state(self, state: dict[str, np.ndarray]) -> None: ...

    @abstractmethod
    def lora_grads(self) -> dict[str, np.ndarray]: ...

    def info(self) -> dict[str, Any]:
        s = self.spec
        n = sum(int(np.prod(v.shape)) for v in self.lora_state().values())
        return {
            "backend": self.backend,
            "model": s.model_id,
            "fingerprint": s.fingerprint,
            "layers": [s.a, s.b],
            "n_layers": s.n_layers,
            "role": "first" if s.is_first else ("last" if s.is_last else "middle"),
            "lora_r": s.lora_r,
            "lora_alpha": s.lora_alpha,
            "lora_params": n,
        }


def cosine_lr(base: float, i: int, total: int, warmup: int = 0, floor: float = 0.1) -> float:
    """Linear warmup then cosine to ``floor * base`` (the schedule of the 27B generalisation run)."""
    if warmup and i < warmup:
        return base * (i + 1) / warmup
    prog = (i - warmup) / max(1, total - warmup)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))
