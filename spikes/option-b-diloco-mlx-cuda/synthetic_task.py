"""Shared synthetic LoRA regression.

Both workers fit the same frozen base plus a rank-r residual. The target
residual is itself rank-r, so a LoRA of that rank can represent it. The
task is a correctness fixture for the bridge and the outer step, not a
wall-clock benchmark.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

SPEC = {
    "in_dim": 16,
    "out_dim": 8,
    "rank": 4,
    "scale": 1.0,
    "n_train": 256,
    "n_val": 128,
    "seed": 1234,
    "module": "net",
}


def build_task(seed: int = int(SPEC["seed"])) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    in_dim = int(SPEC["in_dim"])
    out_dim = int(SPEC["out_dim"])
    rank = int(SPEC["rank"])
    scale = float(SPEC["scale"])
    module = str(SPEC["module"])

    w0 = rng.normal(0.0, 0.1, size=(out_dim, in_dim)).astype(np.float32)
    a_star = rng.normal(0.0, 0.4, size=(rank, in_dim)).astype(np.float32)
    b_star = rng.normal(0.0, 0.4, size=(out_dim, rank)).astype(np.float32)
    # Standard LoRA init: A small, B exactly zero (otherwise the product is
    # nonzero before any step and the first Adam step is harder to read).
    a_init = rng.normal(0.0, 0.02, size=(rank, in_dim)).astype(np.float32)
    b_init = np.zeros((out_dim, rank), dtype=np.float32)

    x_train = rng.normal(0.0, 1.0, size=(int(SPEC["n_train"]), in_dim)).astype(np.float32)
    x_val = rng.normal(0.0, 1.0, size=(int(SPEC["n_val"]), in_dim)).astype(np.float32)

    def targets(x: np.ndarray) -> np.ndarray:
        weight = w0.astype(np.float64) + scale * (b_star.astype(np.float64) @ a_star.astype(np.float64))
        return (x.astype(np.float64) @ weight.T).astype(np.float32)

    return {
        "W0": w0,
        "scale": scale,
        "module": module,
        "x_train": x_train,
        "y_train": targets(x_train),
        "x_val": x_val,
        "y_val": targets(x_val),
        "init": {
            f"{module}.lora_A.weight": a_init,
            f"{module}.lora_B.weight": b_init,
        },
    }


def shard_rows(x: np.ndarray, y: np.ndarray, index: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Interleaved shard so each worker sees the same distribution."""
    if count <= 1:
        return x, y
    if index < 0 or index >= count:
        raise ValueError(f"shard index {index} out of range for count {count}")
    rows = np.arange(index, x.shape[0], count)
    return x[rows], y[rows]


def predict(x: np.ndarray, w0: np.ndarray, lora_a_pt: np.ndarray, lora_b_pt: np.ndarray, scale: float) -> np.ndarray:
    """PEFT forward: ``x @ (W + scale * B @ A).T`` with A (r, in), B (out, r)."""
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(w0, dtype=np.float64)
    a64 = np.asarray(lora_a_pt, dtype=np.float64)
    b64 = np.asarray(lora_b_pt, dtype=np.float64)
    return x64 @ w64.T + float(scale) * (x64 @ a64.T @ b64.T)


def validation_mse(canonical: Mapping[str, np.ndarray], task: Mapping[str, object]) -> float:
    module = str(task["module"])
    pred = predict(
        task["x_val"],  # type: ignore[arg-type]
        task["W0"],  # type: ignore[arg-type]
        canonical[f"{module}.lora_A.weight"],
        canonical[f"{module}.lora_B.weight"],
        float(task["scale"]),  # type: ignore[arg-type]
    )
    y = np.asarray(task["y_val"], dtype=np.float64)
    return float(np.mean((pred - y) ** 2))


def mlx_layout_grads(
    x: np.ndarray,
    y: np.ndarray,
    w0: np.ndarray,
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    scale: float,
    out_dtype: np.dtype | type = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean-MSE gradients in MLX layout.

    ``lora_a`` is ``(in, r)``, ``lora_b`` is ``(r, out)``, ``w0`` is ``(out, in)``.
    ``y_hat = x @ w0.T + scale * (x @ lora_a) @ lora_b``.
    """
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    a64 = np.asarray(lora_a, dtype=np.float64)
    b64 = np.asarray(lora_b, dtype=np.float64)
    w64 = np.asarray(w0, dtype=np.float64)
    z = x64 @ a64
    y_hat = x64 @ w64.T + float(scale) * (z @ b64)
    # torch.mean divides by every element, not by the batch size.
    dy = (2.0 / y_hat.size) * (y_hat - y64)
    dlow = float(scale) * dy
    g_b = z.T @ dlow
    g_a = x64.T @ (dlow @ b64.T)
    return g_a.astype(out_dtype), g_b.astype(out_dtype)
