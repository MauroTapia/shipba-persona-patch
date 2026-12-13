"""Stage 1 of the split: layers [K, N) + head + loss, behind stdlib HTTP.

    GET  /health   -> JSON: ok, config fingerprint, split K, steps, param counts
    POST /step     -> body: protocol frame with ``h`` (B,T,D) and ``labels`` (B,T)
                      meta: wire, fingerprint, step (bool), loss_scale (float)
                   <- body: protocol frame with ``grad_h`` (B,T,D)
                      meta: loss, opt_step, server_ms

One POST = Stage1 forward + loss + backward. ``grad_h`` is dL/dH_K, which
Stage 0 feeds into ``H_K.backward(grad_h)``. If ``meta.step`` is true the
server applies AdamW to its own LoRA factors and zeroes grads; if false the
grads accumulate (gradient accumulation across micro-batches).

The server never initiates a connection. Stage 0 is the client, so Stage 1
can sit behind cloudflared and Stage 0 can be on a NAT'd box, or the other
way around (swap which side runs which file).
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import torch

import protocol
from model_parts import (
    Stage1,
    ToyConfig,
    add_model_args,
    config_from_args,
    lora_params,
    make_optimizer,
    param_counts,
)

MAX_BODY = 1 << 31


class Stage1Service:
    """Holds the Stage 1 module and its optimizer. Thread-safe ``step``."""

    def __init__(self, stage1: torch.nn.Module, fingerprint: str, lr: float, weight_decay: float = 0.0, device: str = "cpu", info: dict | None = None):
        self.stage1 = stage1.to(device)
        self.device = device
        self.fingerprint = fingerprint
        self.opt = make_optimizer(lora_params(self.stage1).values(), lr=lr, weight_decay=weight_decay)
        self.opt_steps = 0
        self.requests = 0
        self.lock = threading.Lock()
        self.info = info or {}
        self.compute_dtype = next(iter(lora_params(self.stage1).values())).dtype

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "fingerprint": self.fingerprint,
            "opt_steps": self.opt_steps,
            "requests": self.requests,
            "params": param_counts(self.stage1),
            **self.info,
        }

    def step(self, frame: bytes) -> bytes:
        tensors, meta = protocol.decode(frame)
        if meta.get("fingerprint") not in (None, self.fingerprint):
            raise PermissionError(f"config fingerprint mismatch: client {meta.get('fingerprint')} != server {self.fingerprint}")
        wire = meta.get("wire", "fp32")
        t0 = time.perf_counter()
        with self.lock:
            if hasattr(self.stage1, "set_request_meta"):
                self.stage1.set_request_meta(meta)
            h = torch.from_numpy(tensors["h"]).to(self.device).to(self.compute_dtype).requires_grad_(True)
            labels = torch.from_numpy(tensors["labels"].astype(np.int64)).to(self.device)
            loss = self.stage1(h, labels)
            scale = float(meta.get("loss_scale", 1.0))
            (loss * scale).backward()
            grad = h.grad.detach().to(torch.float16 if wire == "fp16" else torch.float32).cpu().numpy()
            if meta.get("step", True):
                self.opt.step()
                self.opt.zero_grad(set_to_none=True)
                self.opt_steps += 1
            self.requests += 1
            opt_steps = self.opt_steps
        ms = (time.perf_counter() - t0) * 1000.0
        return protocol.encode({"grad_h": grad}, {"loss": float(loss.item()), "opt_step": opt_steps, "server_ms": ms, "wire": wire}, wire=wire)


def make_handler(service: Stage1Service) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        # headers and body go out in separate writes; without TCP_NODELAY,
        # Nagle + delayed ACK added ~100 ms per round trip in our localhost test
        disable_nagle_algorithm = True

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("/health", ""):
                self._json(200, service.health())
            else:
                self._json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path != "/step":
                self._json(404, {"error": "not_found"})
                return
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_BODY:
                self._json(400, {"error": "bad_length"})
                return
            body = self.rfile.read(n)
            try:
                out = service.step(body)
            except PermissionError as exc:
                self._json(409, {"error": "fingerprint_mismatch", "detail": str(exc)})
                return
            except (protocol.ProtocolError, KeyError) as exc:
                self._json(400, {"error": "bad_frame", "detail": str(exc)})
                return
            self._send(200, out, protocol.CONTENT_TYPE)

    return Handler


def serve_in_thread(service: Stage1Service, host: str = "127.0.0.1", port: int = 0) -> tuple[ThreadingHTTPServer, threading.Thread]:
    server = ThreadingHTTPServer((host, port), make_handler(service))
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    return server, th


def build_toy_service(cfg: ToyConfig, k: int, lr: float, weight_decay: float = 0.0) -> Stage1Service:
    stage = Stage1(cfg, k)
    return Stage1Service(stage, cfg.fingerprint(), lr=lr, weight_decay=weight_decay, info={"backend": "toy", "split_k": k, "n_layers": cfg.n_layers})


def build_toy_middle_service(cfg: ToyConfig, k1: int, k2: int, downstream: str, lr: float, wire: str = "fp32", weight_decay: float = 0.0) -> Stage1Service:
    """3-way relay: layers [k1, k2) here, layers [k2, N) + head at ``downstream``."""
    from torch import nn

    from model_parts import Block
    from pipeline import MiddleStage, RemoteTail

    if not 0 < k1 < k2 < cfg.n_layers:
        raise ValueError("need 0 < k1 < k2 < n_layers")
    layers = nn.ModuleDict({str(i): Block(cfg, i) for i in range(k1, k2)})
    stage = MiddleStage(layers, RemoteTail(downstream, cfg.fingerprint(), wire))
    return Stage1Service(
        stage, cfg.fingerprint(), lr=lr, weight_decay=weight_decay, info={"backend": "toy", "role": "middle", "layers": [k1, k2], "n_layers": cfg.n_layers}
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Split-LoRA Stage 1 server (layers K..N-1 + head + loss)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--backend", choices=("toy", "hf"), default="toy")
    p.add_argument("--model", default=None, help="HF model id or local dir (backend=hf)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="float32", choices=("float32", "bfloat16", "float16"))
    p.add_argument("--role", choices=("tail", "middle"), default="tail", help="middle = 3-way relay (toy backend)")
    p.add_argument("--split-k2", type=int, default=None, help="middle: this node owns layers [K, K2)")
    p.add_argument("--downstream", default=None, help="middle: URL of the tail stage")
    p.add_argument("--wire", choices=tuple(protocol.WIRE_DTYPES), default="fp32", help="middle: wire to downstream")
    add_model_args(p)
    a = p.parse_args(argv)
    if a.role == "middle":
        cfg = config_from_args(a)
        if a.split_k is None or a.split_k2 is None or not a.downstream:
            raise SystemExit("--role middle needs --split-k, --split-k2 and --downstream")
        service = build_toy_middle_service(cfg, a.split_k, a.split_k2, a.downstream, a.lr, a.wire, a.weight_decay)
    elif a.backend == "toy":
        cfg = config_from_args(a)
        k = a.split_k or cfg.n_layers // 2
        service = build_toy_service(cfg, k, a.lr, a.weight_decay)
    else:
        import hf_split

        if not a.model:
            raise SystemExit("--backend hf needs --model")
        stage, fp, info = hf_split.load_stage(
            a.model, stage=1, k=a.split_k, lora_r=a.lora_r, lora_alpha=a.lora_alpha, device=a.device, dtype=a.dtype, seed=a.seed, grad_ckpt=a.grad_ckpt
        )
        service = Stage1Service(stage, fp, lr=a.lr, weight_decay=a.weight_decay, device=a.device, info=info)
    server, _ = serve_in_thread(service, a.host, a.port)
    print(json.dumps({"listening": f"http://{a.host}:{server.server_address[1]}", **service.health()}), flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
