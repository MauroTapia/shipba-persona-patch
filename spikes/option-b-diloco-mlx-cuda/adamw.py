"""AdamW used by the MLX-layout worker.

Matches the single-tensor PyTorch AdamW step (``foreach=False``):
decoupled weight decay first, then bias-corrected moments. Moments stay
in float32, which is what ``torch.optim.AdamW`` stores by default.
"""

from __future__ import annotations

import numpy as np


class AdamW:
    def __init__(
        self,
        params: list[np.ndarray],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.lr = float(lr)
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.m = [np.zeros_like(p, dtype=np.float32) for p in params]
        self.v = [np.zeros_like(p, dtype=np.float32) for p in params]
        self.t = 0

    def step(self, params: list[np.ndarray], grads: list[np.ndarray]) -> list[np.ndarray]:
        if len(params) != len(grads) or len(params) != len(self.m):
            raise ValueError("AdamW param/grad arity mismatch")
        beta1, beta2 = self.betas
        self.t += 1
        updated: list[np.ndarray] = []
        for index, (param, grad) in enumerate(zip(params, grads)):
            p = np.array(param, dtype=np.float32, copy=True)
            g = np.asarray(grad, dtype=np.float32)
            if self.weight_decay:
                p *= np.float32(1.0 - self.lr * self.weight_decay)
            self.m[index] = np.float32(beta1) * self.m[index] + np.float32(1.0 - beta1) * g
            self.v[index] = np.float32(beta2) * self.v[index] + np.float32(1.0 - beta2) * (g * g)
            bias_c1 = np.float32(1.0 - beta1**self.t)
            bias_c2 = np.float32(1.0 - beta2**self.t)
            step_size = np.float32(self.lr) / bias_c1
            denom = np.sqrt(self.v[index]) / np.sqrt(bias_c2) + np.float32(self.eps)
            p = p - step_size * (self.m[index] / denom)
            updated.append(p)
        return updated
