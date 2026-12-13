"""Single-node LoRA baseline: the whole HF model on one device.

This is the "1 node" side of the demo. Same LoRA (targets, r, alpha, seed)
and same data as the split path, so the losses are comparable. On a 16 GB
Mac with Qwen2.5-7B in bf16 this is expected to fail to allocate; that
failure, printed, is the point. See RUNBOOK-split-mac.md.

    python train_single.py --model Qwen/Qwen2.5-7B --device mps --dtype bfloat16 --steps 5
"""

from __future__ import annotations

import argparse
import json
import time

import torch
from torch import nn

import hf_split
from model_parts import make_optimizer


def mem_report(device: str) -> dict:
    """Allocator view of device memory, GiB. Best effort; keys depend on backend."""
    g = 2**30
    if device.startswith("cuda") and torch.cuda.is_available():
        return {"cuda_max_allocated_gib": torch.cuda.max_memory_allocated() / g, "cuda_reserved_gib": torch.cuda.memory_reserved() / g}
    if device == "mps" and torch.backends.mps.is_available():
        return {"mps_driver_allocated_gib": torch.mps.driver_allocated_memory() / g, "mps_current_allocated_gib": torch.mps.current_allocated_memory() / g}
    return {}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16", "float16"))
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--text-file", default=None)
    a = p.parse_args(argv)

    from transformers import AutoModelForCausalLM

    t0 = time.perf_counter()
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=hf_split._DTYPES[a.dtype]).to(a.device)
        n = len(model.model.layers)
        # One stage that owns everything = single node; reuse the split modules for identical math.
        s0, s1 = hf_split.split_model(model, n // 2, a.lora_r, a.lora_alpha, a.seed, grad_ckpt=a.grad_ckpt)
        full = nn.ModuleList([s0, s1])
        opt = make_optimizer([q for q in full.parameters() if q.requires_grad], lr=a.lr)
        batch = hf_split.text_batches(a.model, a.text_file, a.batch, a.seq)
        print(json.dumps({"loaded_s": time.perf_counter() - t0, "layers": n, **mem_report(a.device)}), flush=True)
        for s in range(a.steps):
            ids, labels = batch(s)
            t = time.perf_counter()
            loss = s1(s0(ids.to(a.device)), labels.to(a.device))
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            print(json.dumps({"step": s, "loss": float(loss), "step_s": time.perf_counter() - t, **mem_report(a.device)}), flush=True)
    except (RuntimeError, MemoryError) as exc:  # OOM surfaces as RuntimeError on MPS/CUDA
        print(json.dumps({"result": "FAILED", "error": str(exc).splitlines()[0][:300], **mem_report(a.device)}), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
