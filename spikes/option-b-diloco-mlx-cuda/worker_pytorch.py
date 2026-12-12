"""PyTorch / CUDA LoRA-DiLoCo worker.

Designed for a Kaggle T4 (or CPU when no CUDA is visible). Two modes:

* ``--mode synthetic`` trains the shared tiny LoRA regression. This is the
  path the unit test runs, and the path to prove the laptop can talk to
  the coordinator before anyone downloads a real model.
* ``--mode hf`` is the scaffold for a causal LM + PEFT LoRA. It is not
  imported by the test and it does not download anything until you pass
  ``--model``.

The pseudo-gradient posted to the coordinator is always in the canonical
PEFT layout: ``Δθ = θ_global - θ_local`` on ``lora_A.weight`` / ``lora_B.weight``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

from client import CoordinatorClient
from synthetic_task import SPEC, build_task, shard_rows
from tensor_bridge import subtract_state


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PyTorch LoRA-DiLoCo worker (Kaggle T4 or CPU)")
    parser.add_argument("--coordinator", required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--mode", choices=("synthetic", "hf"), default="synthetic")
    parser.add_argument("--outer-rounds", type=int, default=3)
    parser.add_argument("--inner-steps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=int(SPEC["seed"]))
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--fixed-throughput", type=float, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--wait-timeout", type=float, default=120.0)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="HF id used only by --mode hf")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--hf-seq-len", type=int, default=64)
    return parser


def resolve_device(name: str) -> str:
    import torch

    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("cuda was requested but torch.cuda.is_available() is false")
    return name


def backend_name(device: str) -> str:
    return "cuda" if device.startswith("cuda") else "cpu"


def train_synthetic(
    state: Mapping[str, np.ndarray],
    *,
    steps: int,
    lr: float,
    weight_decay: float,
    seed: int,
    shard_index: int,
    shard_count: int,
    device: str,
) -> tuple[dict[str, np.ndarray], float, float]:
    """H steps of AdamW on the shared regression. Returns canonical weights, loss, examples/sec."""
    import torch

    torch.manual_seed(seed)
    task = build_task(seed)
    module = str(task["module"])
    x_np, y_np = shard_rows(task["x_train"], task["y_train"], shard_index, shard_count)  # type: ignore[arg-type]
    key_a = f"{module}.lora_A.weight"
    key_b = f"{module}.lora_B.weight"
    dev = torch.device(device)
    a = torch.nn.Parameter(torch.from_numpy(np.array(state[key_a], dtype=np.float32, copy=True)).to(dev))
    b = torch.nn.Parameter(torch.from_numpy(np.array(state[key_b], dtype=np.float32, copy=True)).to(dev))
    w0 = torch.from_numpy(np.asarray(task["W0"], dtype=np.float32)).to(dev)
    x = torch.from_numpy(np.asarray(x_np, dtype=np.float32)).to(dev)
    y = torch.from_numpy(np.asarray(y_np, dtype=np.float32)).to(dev)
    scale = float(task["scale"])  # type: ignore[arg-type]
    opt = torch.optim.AdamW([a, b], lr=lr, weight_decay=weight_decay, foreach=False)
    started = time.perf_counter()
    loss_value = 0.0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = x @ w0.T + scale * (x @ a.T @ b.T)
        loss = torch.mean((pred - y) ** 2)
        loss.backward()
        opt.step()
        loss_value = float(loss.detach().item())
    elapsed = max(time.perf_counter() - started, 1e-9)
    examples_per_sec = float(x.shape[0] * steps) / elapsed
    local = {
        key_a: a.detach().to("cpu").numpy().astype(np.float32, copy=False),
        key_b: b.detach().to("cpu").numpy().astype(np.float32, copy=False),
    }
    return local, loss_value, examples_per_sec


def run_rounds(args: argparse.Namespace, train_fn: Any, backend: str, runtime: str) -> dict[str, Any]:
    client = CoordinatorClient(args.coordinator, timeout=args.wait_timeout)
    pulled_steps: list[int] = []
    pulled_hashes: list[str] = []
    losses: list[float] = []
    for _ in range(args.outer_rounds):
        state, base_step, digest = client.pull_weights()
        pulled_steps.append(base_step)
        pulled_hashes.append(digest)
        local, loss_value, measured = train_fn(state)
        throughput = float(args.fixed_throughput) if args.fixed_throughput is not None else measured
        delta = subtract_state(state, local)
        client.submit_delta(
            delta,
            worker_id=args.worker_id,
            backend=backend,
            runtime=runtime,
            base_step=base_step,
            local_steps=args.inner_steps,
            local_loss=loss_value,
            throughput=throughput,
            throughput_unit="examples" if args.mode == "synthetic" else "tokens",
        )
        client.wait_until_step(base_step, timeout=args.wait_timeout)
        losses.append(loss_value)
        print(
            f"[{args.worker_id}] base={base_step} loss={loss_value:.6f} throughput={throughput:.2f} sha={digest[:12]}",
            file=sys.stderr,
            flush=True,
        )
    return {
        "worker_id": args.worker_id,
        "backend": backend,
        "runtime": runtime,
        "pulled_steps": pulled_steps,
        "pulled_hashes": pulled_hashes,
        "losses": losses,
    }


def run_synthetic(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    backend = backend_name(device)

    def train_fn(state: Mapping[str, np.ndarray]) -> tuple[dict[str, np.ndarray], float, float]:
        return train_synthetic(
            state,
            steps=args.inner_steps,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            device=device,
        )

    return run_rounds(args, train_fn, backend=backend, runtime=f"torch-{device}")


def _iter_lora_weights(model: Any):
    for name, param in model.named_parameters():
        if "lora_A" not in name and "lora_B" not in name:
            continue
        if name.endswith("weight"):
            yield name, param


def _peft_canonical(model: Any) -> dict[str, np.ndarray]:
    from tensor_bridge import pytorch_to_canonical

    raw = {name: param.detach().float().cpu().numpy() for name, param in _iter_lora_weights(model)}
    if not raw:
        raise RuntimeError("PEFT model has no lora_A/lora_B weights")
    return pytorch_to_canonical(raw)


def _load_canonical_into_peft(model: Any, canonical: Mapping[str, np.ndarray]) -> None:
    import torch

    from tensor_bridge import peft_key_to_canonical

    index = {peft_key_to_canonical(name): name for name, _ in _iter_lora_weights(model)}
    missing = [key for key in canonical if key not in index]
    if missing:
        raise RuntimeError(f"canonical keys not found in the PEFT model: {missing[:4]}")
    named = dict(model.named_parameters())
    with torch.no_grad():
        for key, value in canonical.items():
            param = named[index[key]]
            tensor = torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32))
            param.copy_(tensor.to(device=param.device, dtype=param.dtype))


def run_hf(args: argparse.Namespace) -> dict[str, Any]:
    """One real HF + PEFT worker. Downloads the model the first time it runs."""
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "hf mode needs transformers and peft (`pip install transformers peft`). " + str(exc)
        ) from exc

    device = resolve_device(args.device)
    backend = backend_name(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_rank * 2,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.to(device)
    texts = [
        "El clúster es la notebook que ya tenés más una GPU prestada.",
        "Fine-tuning de un modelo abierto sin InfiniBand.",
        "El pseudo-gradiente de LoRA pesa megabytes, no gigabytes.",
    ]

    def train_fn(state: Mapping[str, np.ndarray]) -> tuple[dict[str, np.ndarray], float, float]:
        _load_canonical_into_peft(model, state)
        params = [p for name, p in model.named_parameters() if p.requires_grad and "lora_" in name]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
        model.train()
        tokens = 0
        loss_value = 0.0
        started = time.perf_counter()
        for step in range(args.inner_steps):
            batch = [texts[step % len(texts)]]
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.hf_seq_len,
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            opt.zero_grad(set_to_none=True)
            out = model(**encoded, labels=encoded["input_ids"])
            out.loss.backward()
            opt.step()
            loss_value = float(out.loss.detach().item())
            tokens += int(encoded["input_ids"].numel())
        elapsed = max(time.perf_counter() - started, 1e-9)
        return _peft_canonical(model), loss_value, tokens / elapsed

    return run_rounds(args, train_fn, backend=backend, runtime=f"hf-{device}")


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.mode == "synthetic":
        return run_synthetic(args)
    if args.mode == "hf":
        return run_hf(args)
    raise SystemExit(f"unknown mode {args.mode}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    report = run(args)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
