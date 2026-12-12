"""Apple Silicon MLX LoRA-DiLoCo worker.

On a Mac with ``mlx`` installed, each inner step runs the forward and the
backward on Metal (``mlx.core`` / ``mlx.nn``) and applies the shared NumPy
AdamW to the LoRA factors. Those factors are a few MB; the matmul is the
part that has to sit on the GPU. The AdamW update is the same function the
Linux simulator uses, so CI checks the identical step.

Without ``mlx`` (Linux CI, Kaggle, a hackathon laptop that is not a Mac)
the worker falls back to a NumPy simulator of the MLX layout:

    lora_a (in_dim, r), lora_b (r, out_dim)
    y = x @ W.T + scale * (x @ lora_a) @ lora_b

The tensors posted to the coordinator are converted back to the canonical
PEFT layout before ``Δθ = θ_global - θ_local`` is computed. A wrong
transpose shows up as a failed round-trip or as a validation loss that
does not fall.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

from adamw import AdamW
from client import CoordinatorClient
from synthetic_task import SPEC, build_task, mlx_layout_grads, shard_rows
from tensor_bridge import canonical_to_mlx, mlx_to_canonical, subtract_state


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MLX LoRA-DiLoCo worker (Apple Silicon, NumPy fallback)")
    parser.add_argument("--coordinator", required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--mode", choices=("synthetic",), default="synthetic")
    parser.add_argument("--outer-rounds", type=int, default=3)
    parser.add_argument("--inner-steps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=int(SPEC["seed"]))
    parser.add_argument("--fixed-throughput", type=float, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--wait-timeout", type=float, default=120.0)
    parser.add_argument(
        "--force-numpy",
        action="store_true",
        help="use the MLX-layout NumPy simulator even if mlx is installed",
    )
    return parser


def mlx_is_available() -> bool:
    import importlib

    try:
        importlib.import_module("mlx.core")
        importlib.import_module("mlx.nn")
    except ImportError:
        return False
    return True


def train_numpy_sim(
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    w0: np.ndarray,
    scale: float,
    steps: int,
    lr: float,
    weight_decay: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    a = np.array(lora_a, dtype=np.float32, copy=True)
    b = np.array(lora_b, dtype=np.float32, copy=True)
    opt = AdamW([a, b], lr=lr, weight_decay=weight_decay)
    loss_value = 0.0
    for _ in range(steps):
        g_a, g_b = mlx_layout_grads(x, y, w0, a, b, scale)
        y_hat = x.astype(np.float64) @ w0.astype(np.float64).T + scale * (
            (x.astype(np.float64) @ a.astype(np.float64)) @ b.astype(np.float64)
        )
        loss_value = float(np.mean((y_hat - y.astype(np.float64)) ** 2))
        stepped = opt.step([a, b], [g_a, g_b])
        a, b = stepped
    return a, b, loss_value


def train_mlx_metal(
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    w0: np.ndarray,
    scale: float,
    steps: int,
    lr: float,
    weight_decay: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Forward + backward on Metal. AdamW via the shared NumPy implementation."""
    import mlx.core as mx
    from mlx import nn

    w0_mx = mx.array(np.ascontiguousarray(w0, dtype=np.float32))
    linear = nn.Linear(int(w0.shape[1]), int(w0.shape[0]), bias=False)
    if tuple(linear.weight.shape) != tuple(w0_mx.shape):
        raise RuntimeError(
            f"mlx.nn.Linear.weight has shape {tuple(linear.weight.shape)}, "
            f"expected (out, in)={tuple(w0_mx.shape)}. Refusing to guess a transpose."
        )
    linear.weight = w0_mx
    if hasattr(linear, "freeze"):
        linear.freeze()

    x_mx = mx.array(np.ascontiguousarray(x, dtype=np.float32))
    y_mx = mx.array(np.ascontiguousarray(y, dtype=np.float32))
    a_np = np.array(lora_a, dtype=np.float32, copy=True)
    b_np = np.array(lora_b, dtype=np.float32, copy=True)
    opt = AdamW([a_np, b_np], lr=lr, weight_decay=weight_decay)

    def loss_fn(a: Any, b: Any) -> Any:
        pred = linear(x_mx) + scale * ((x_mx @ a) @ b)
        return mx.mean((pred - y_mx) ** 2)

    value_and_grad = mx.value_and_grad(loss_fn, argnums=(0, 1))
    loss_value = 0.0
    for _ in range(steps):
        loss, grads = value_and_grad(mx.array(a_np), mx.array(b_np))
        g_a_mx, g_b_mx = grads
        mx.eval(loss, g_a_mx, g_b_mx)
        g_a = np.array(g_a_mx, dtype=np.float32)
        g_b = np.array(g_b_mx, dtype=np.float32)
        a_np, b_np = opt.step([a_np, b_np], [g_a, g_b])
        loss_value = float(np.array(loss))
    return a_np, b_np, loss_value


def train_synthetic(
    state: Mapping[str, np.ndarray],
    *,
    steps: int,
    lr: float,
    weight_decay: float,
    seed: int,
    shard_index: int,
    shard_count: int,
    force_numpy: bool,
) -> tuple[dict[str, np.ndarray], float, float, str]:
    task = build_task(seed)
    x_np, y_np = shard_rows(task["x_train"], task["y_train"], shard_index, shard_count)  # type: ignore[arg-type]
    mlx_state = canonical_to_mlx(state)
    module = str(task["module"])
    lora_a = mlx_state[f"{module}.lora_a"]
    lora_b = mlx_state[f"{module}.lora_b"]
    use_metal = mlx_is_available() and not force_numpy
    started = time.perf_counter()
    trainer = train_mlx_metal if use_metal else train_numpy_sim
    a_final, b_final, loss_value = trainer(
        lora_a,
        lora_b,
        x_np,
        y_np,
        np.asarray(task["W0"]),
        float(task["scale"]),  # type: ignore[arg-type]
        steps,
        lr,
        weight_decay,
    )
    elapsed = max(time.perf_counter() - started, 1e-9)
    examples_per_sec = float(x_np.shape[0] * steps) / elapsed
    local_mlx = {f"{module}.lora_a": a_final, f"{module}.lora_b": b_final}
    runtime = "metal" if use_metal else "numpy-sim"
    return mlx_to_canonical(local_mlx), loss_value, examples_per_sec, runtime


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.mode != "synthetic":
        raise SystemExit("worker_mlx.py currently ships the synthetic task; real MLX-LM LoRA is Sunday")
    client = CoordinatorClient(args.coordinator, timeout=args.wait_timeout)
    pulled_steps: list[int] = []
    pulled_hashes: list[str] = []
    losses: list[float] = []
    runtime = "numpy-sim"
    for _ in range(args.outer_rounds):
        state, base_step, digest = client.pull_weights()
        pulled_steps.append(base_step)
        pulled_hashes.append(digest)
        local, loss_value, measured, runtime = train_synthetic(
            state,
            steps=args.inner_steps,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            force_numpy=args.force_numpy,
        )
        throughput = float(args.fixed_throughput) if args.fixed_throughput is not None else measured
        delta = subtract_state(state, local)
        client.submit_delta(
            delta,
            worker_id=args.worker_id,
            backend="mlx",
            runtime=runtime,
            base_step=base_step,
            local_steps=args.inner_steps,
            local_loss=loss_value,
            throughput=throughput,
            throughput_unit="examples",
        )
        client.wait_until_step(base_step, timeout=args.wait_timeout)
        losses.append(loss_value)
        print(
            f"[{args.worker_id}] base={base_step} loss={loss_value:.6f} throughput={throughput:.2f} runtime={runtime} sha={digest[:12]}",
            file=sys.stderr,
            flush=True,
        )
    return {
        "worker_id": args.worker_id,
        "backend": "mlx",
        "runtime": runtime,
        "pulled_steps": pulled_steps,
        "pulled_hashes": pulled_hashes,
        "losses": losses,
    }


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    print(json.dumps(run(args)), flush=True)


if __name__ == "__main__":
    main()
