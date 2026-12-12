"""Outer optimizer for LoRA-DiLoCo.

The inner optimizer (AdamW) stays on the worker. This module only applies
the outer step from Douillard et al., with two aggregators:

* sync: throughput-weighted average of a quorum of pseudo-gradients
* async: the same average, then multiplied by the throughput-weighted
  freshness ``1 / (1 + λ σ)`` so a stale Mac update does not take a full step

Nesterov matches ``torch.optim.SGD(nesterov=True)``::

    v <- μ v + Δ
    θ <- θ - η (μ v + Δ)

With ``μ = 0`` and ``η = 1`` and weights that sum to 1,
``θ_new = Σ w_i θ_i`` (FedAvg), because ``Δ_i = θ - θ_i``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


class OuterOptError(ValueError):
    pass


def nesterov_update(
    theta: Mapping[str, np.ndarray],
    velocity: Mapping[str, np.ndarray],
    delta: Mapping[str, np.ndarray],
    lr: float,
    momentum: float,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """One outer Nesterov step. Computation is float64; dtypes are not forced."""
    if set(delta) != set(theta):
        raise OuterOptError(f"delta/theta key mismatch: {sorted(set(delta) ^ set(theta))}")
    if not np.isfinite(lr) or not np.isfinite(momentum):
        raise OuterOptError("lr and momentum must be finite")
    new_theta: dict[str, np.ndarray] = {}
    new_velocity: dict[str, np.ndarray] = {}
    for key in theta:
        grad = np.asarray(delta[key], dtype=np.float64)
        if not np.isfinite(grad).all():
            raise OuterOptError(f"non-finite delta for {key}")
        prev = velocity.get(key)
        if prev is None:
            prev_v = np.zeros_like(grad, dtype=np.float64)
        else:
            prev_v = np.asarray(prev, dtype=np.float64)
            if prev_v.shape != grad.shape:
                raise OuterOptError(f"velocity shape mismatch for {key}")
        updated_v = momentum * prev_v + grad
        updated_theta = np.asarray(theta[key], dtype=np.float64) - lr * (momentum * updated_v + grad)
        new_velocity[key] = updated_v
        new_theta[key] = updated_theta
    return new_theta, new_velocity


def aggregate_deltas(
    deltas: Sequence[Mapping[str, np.ndarray]],
    throughputs: Sequence[float],
    stalenesses: Sequence[int] | None = None,
    staleness_coef: float = 1.0,
    scale_by_freshness: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Throughput-weighted average of pseudo-gradients.

    Sync (``scale_by_freshness=False``): ``w_i ∝ τ_i``.

    Async (``scale_by_freshness=True``): ``fresh_i = 1 / (1 + λ σ_i)``,
    ``w_i ∝ τ_i fresh_i``, and the averaged delta is multiplied by
    ``Σ w_i fresh_i``. A lone fresh worker (σ = 0) is unchanged. A lone
    worker with staleness σ is scaled by ``1 / (1 + λ σ)``.
    """
    count = len(deltas)
    if count == 0:
        raise OuterOptError("no deltas to aggregate")
    if len(throughputs) != count:
        raise OuterOptError("throughput list does not match deltas")
    if stalenesses is None:
        stalenesses = [0] * count
    if len(stalenesses) != count:
        raise OuterOptError("staleness list does not match deltas")
    if not np.isfinite(staleness_coef) or staleness_coef < 0:
        raise OuterOptError("staleness_coef must be >= 0")

    keys = set(deltas[0])
    if not keys:
        raise OuterOptError("empty delta")
    shapes = {key: np.asarray(deltas[0][key]).shape for key in keys}
    for index, delta in enumerate(deltas):
        if set(delta) != keys:
            raise OuterOptError(f"delta {index} keys differ from the first delta")
        for key in keys:
            arr = np.asarray(delta[key])
            if arr.shape != shapes[key]:
                raise OuterOptError(f"delta {index} shape mismatch on {key}")
            if not np.isfinite(arr).all():
                raise OuterOptError(f"non-finite delta from contributor {index} on {key}")

    freshness: list[float] = []
    raw_weights: list[float] = []
    for throughput, staleness in zip(throughputs, stalenesses):
        tau = float(throughput)
        sigma = int(staleness)
        if not np.isfinite(tau) or tau <= 0:
            raise OuterOptError(f"throughput must be positive, got {throughput}")
        if sigma < 0:
            raise OuterOptError(f"staleness must be >= 0, got {staleness}")
        fresh = 1.0 / (1.0 + float(staleness_coef) * float(sigma))
        freshness.append(fresh)
        raw_weights.append(tau * fresh if scale_by_freshness else tau)

    weights = np.asarray(raw_weights, dtype=np.float64)
    weights = weights / weights.sum()
    fresh_arr = np.asarray(freshness, dtype=np.float64)
    freshness_scale = float(weights @ fresh_arr) if scale_by_freshness else 1.0

    averaged: dict[str, np.ndarray] = {}
    for key in keys:
        acc = np.zeros(shapes[key], dtype=np.float64)
        for weight, delta in zip(weights, deltas):
            acc += weight * np.asarray(delta[key], dtype=np.float64)
        averaged[key] = acc * freshness_scale

    info: dict[str, object] = {
        "n": count,
        "weights": [float(w) for w in weights],
        "freshness": freshness,
        "freshness_scale": freshness_scale,
        "throughputs": [float(t) for t in throughputs],
        "stalenesses": [int(s) for s in stalenesses],
    }
    return averaged, info
