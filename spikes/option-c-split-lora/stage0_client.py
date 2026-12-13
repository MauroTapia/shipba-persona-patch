"""Stage 0 of the split: embedding + layers [0, K), HTTP client of Stage 1.

One training step:

    H_K = stage0(input_ids)                         # local forward
    POST /step  {h: H_K, labels}                    # wire fp32 or fp16
    grad_h = response.grad_h                        # dL/dH_K from Stage 1
    H_K.backward(grad_h)                            # local backward
    AdamW step on Stage 0 LoRA factors

Both stages step on the same micro-batch, so the update equals a
single-node AdamW step (AdamW is per-tensor; splitting the parameter list
across two optimizers changes nothing). Exceptions: global grad-norm
clipping needs one scalar exchanged; this spike does not clip.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from dataclasses import dataclass

import numpy as np
import torch

import protocol
from model_parts import (
    Stage0,
    add_model_args,
    config_from_args,
    lora_params,
    make_batch,
    make_optimizer,
)


@dataclass
class StepStats:
    loss: float
    opt_step: int
    fwd_ms: float
    rtt_ms: float
    server_ms: float
    bwd_ms: float
    bytes_up: int
    bytes_down: int


class Stage1Client:
    def __init__(self, url: str, timeout: float = 600.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def health(self) -> dict:
        with urllib.request.urlopen(f"{self.url}/health", timeout=self.timeout) as r:
            return json.loads(r.read())

    def post_step(self, frame: bytes) -> bytes:
        req = urllib.request.Request(f"{self.url}/step", data=frame, method="POST", headers={"Content-Type": protocol.CONTENT_TYPE})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return r.read()


class Stage0Trainer:
    def __init__(self, stage0: torch.nn.Module, url: str, fingerprint: str, lr: float, wire: str = "fp32", weight_decay: float = 0.0, device: str = "cpu"):
        self.stage0 = stage0.to(device)
        self.device = device
        self.client = Stage1Client(url)
        self.fingerprint = fingerprint
        self.wire = wire
        self.opt = make_optimizer(lora_params(self.stage0).values(), lr=lr, weight_decay=weight_decay)

    def train_step(self, ids: torch.Tensor, labels: torch.Tensor, step: bool = True, loss_scale: float = 1.0) -> StepStats:
        t0 = time.perf_counter()
        h = self.stage0(ids.to(self.device))
        t1 = time.perf_counter()
        frame = protocol.encode(
            {"h": h.detach().to(torch.float16 if self.wire == "fp16" else torch.float32).cpu().numpy(), "labels": labels.cpu().numpy().astype(np.int64)},
            {"wire": self.wire, "fingerprint": self.fingerprint, "step": step, "loss_scale": loss_scale},
            wire=self.wire,
        )
        resp = self.client.post_step(frame)
        t2 = time.perf_counter()
        tensors, meta = protocol.decode(resp)
        grad = torch.from_numpy(tensors["grad_h"]).to(self.device).to(h.dtype)
        h.backward(grad)
        if step:
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
        t3 = time.perf_counter()
        return StepStats(
            loss=float(meta["loss"]),
            opt_step=int(meta["opt_step"]),
            fwd_ms=(t1 - t0) * 1e3,
            rtt_ms=(t2 - t1) * 1e3,
            server_ms=float(meta["server_ms"]),
            bwd_ms=(t3 - t2) * 1e3,
            bytes_up=len(frame),
            bytes_down=len(resp),
        )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Split-LoRA Stage 0 client (embed + layers 0..K-1)")
    p.add_argument("--url", default=None, help="Stage 1 base URL; overrides --host/--port")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--wire", choices=tuple(protocol.WIRE_DTYPES), default="fp32")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--backend", choices=("toy", "hf"), default="toy")
    p.add_argument("--model", default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="float32", choices=("float32", "bfloat16", "float16"))
    p.add_argument("--text-file", default=None, help="backend=hf: plain-text file to train on")
    add_model_args(p)
    a = p.parse_args(argv)
    url = a.url or f"http://{a.host}:{a.port}"

    if a.backend == "toy":
        cfg = config_from_args(a)
        k = a.split_k or cfg.n_layers // 2
        trainer = Stage0Trainer(Stage0(cfg, k), url, cfg.fingerprint(), a.lr, a.wire, a.weight_decay, a.device)

        def batch(i: int):
            return make_batch(cfg, a.batch, a.seq, i)
    else:
        import hf_split

        stage, fp, _ = hf_split.load_stage(a.model, stage=0, k=a.split_k, lora_r=a.lora_r, lora_alpha=a.lora_alpha, device=a.device, dtype=a.dtype, seed=a.seed, grad_ckpt=a.grad_ckpt)
        trainer = Stage0Trainer(stage, url, fp, a.lr, a.wire, a.weight_decay, a.device)
        batch = hf_split.text_batches(a.model, a.text_file, a.batch, a.seq)

    print(json.dumps({"stage1_health": trainer.client.health()}), flush=True)
    for s in range(a.steps):
        for micro in range(a.grad_accum):
            ids, labels = batch(s * a.grad_accum + micro)
            st = trainer.train_step(ids, labels, step=(micro == a.grad_accum - 1), loss_scale=1.0 / a.grad_accum)
        print(json.dumps({"step": s, **st.__dict__}), flush=True)


if __name__ == "__main__":
    main()
