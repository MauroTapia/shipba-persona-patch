"""Stage 0 on Apple Silicon: the toy embed + layers [0, K) in MLX, backward via mx.vjp.

Same math as ``model_parts.Stage0`` (PyTorch). Weights are not re-drawn in
MLX: they are built by the deterministic PyTorch init and copied, so the MLX
Stage 0 holds the bytes the PyTorch Stage 0 and the single-node model hold.
LoRA stays in the PEFT layout here (``A (r, in)``, ``B (out, r)``); this is
our own module, not ``mlx_lm.LoRALinear`` (which stores the transposes, see
RFC-02 §2.4).

The cut, in MLX terms::

    H = f(lora)                                   # forward, evaluated, sent
    g = dL/dH                                     # from Stage 1 over HTTP
    _, (dlora,) = mx.vjp(f, [lora], [g])          # VJP with the received g

``mx.vjp`` takes the cotangent up front, so it re-runs Stage 0's forward
when the gradient arrives. Cost: one extra Stage-0 forward per step.
Upside: no activations are held in memory while waiting on the network.
PyTorch keeps the graph instead (``H.backward(g)``). Both give the same
gradient; the test checks it to 1e-4 when mlx is installed (Metal fp32
matmuls are not bit-identical to CPU).

Without mlx (Linux, CI, Kaggle) the module imports fine, ``MLX_AVAILABLE``
is False and constructing ``Stage0MLX`` raises a clear RuntimeError.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

try:  # Apple Silicon only
    import mlx.core as mx

    MLX_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised on Linux
    mx = None
    MLX_AVAILABLE = False

import protocol
from model_parts import ToyConfig

_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def torch_stage0_state(cfg: ToyConfig, k: int) -> dict[str, np.ndarray]:
    """Deterministic Stage-0 weights from the PyTorch init, as float32 numpy."""
    from model_parts import Stage0

    return {n: p.detach().float().numpy().copy() for n, p in Stage0(cfg, k).named_parameters()}


class Stage0MLX:
    def __init__(self, cfg: ToyConfig, k: int, state: dict[str, np.ndarray] | None = None, lr: float = 1e-2, weight_decay: float = 0.0):
        if not MLX_AVAILABLE:
            raise RuntimeError("mlx is not installed; Stage0MLX runs on Apple Silicon only (pip install mlx)")
        self.cfg, self.k = cfg, k
        state = state if state is not None else torch_stage0_state(cfg, k)
        self.lora_names = sorted(n for n in state if n.endswith(".lora_A") or n.endswith(".lora_B"))
        self.frozen = {n: mx.array(v) for n, v in state.items() if n not in self.lora_names}
        self.lora = [mx.array(state[n]) for n in self.lora_names]
        self.scale = cfg.lora_alpha / cfg.lora_r
        self.lr, self.wd = lr, weight_decay
        self.m = [mx.zeros_like(p) for p in self.lora]
        self.v = [mx.zeros_like(p) for p in self.lora]
        self.t = 0

    # ---- pure forward -------------------------------------------------
    def _lin(self, x, prefix: str, lora: dict):
        y = x @ self.frozen[f"{prefix}.weight"].T
        a = lora.get(f"{prefix}.lora_A")
        if a is not None:
            y = y + self.scale * ((x @ a.T) @ lora[f"{prefix}.lora_B"].T)
        return y

    @staticmethod
    def _rms(x, w, eps=1e-6):
        return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps) * w

    def _block(self, x, i: int, lora: dict):
        c = self.cfg
        b, t, d = x.shape
        p = f"layers.{i}"
        h = self._rms(x, self.frozen[f"{p}.norm1.weight"])

        def heads(z):
            return z.reshape(b, t, c.n_heads, c.head_dim).transpose(0, 2, 1, 3)

        q, kk, v = (heads(self._lin(h, f"{p}.{n}", lora)) for n in ("q_proj", "k_proj", "v_proj"))
        att = (q @ kk.transpose(0, 1, 3, 2)) / math.sqrt(c.head_dim)
        mask = mx.triu(mx.ones((t, t)), k=1).astype(mx.bool_)
        att = mx.where(mask, mx.array(-float("inf")), att)
        att = mx.softmax(att, axis=-1)
        o = (att @ v).transpose(0, 2, 1, 3).reshape(b, t, d)
        x = x + self._lin(o, f"{p}.o_proj", lora)
        h = self._rms(x, self.frozen[f"{p}.norm2.weight"])
        g = self._lin(h, f"{p}.gate_proj", lora)
        g = g * mx.sigmoid(g)
        return x + self._lin(g * self._lin(h, f"{p}.up_proj", lora), f"{p}.down_proj", lora)

    def _forward(self, lora_list, ids):
        lora = dict(zip(self.lora_names, lora_list))
        x = self.frozen["embed.tok"][ids] + self.frozen["embed.pos"][: ids.shape[1]]
        for i in range(self.k):
            x = self._block(x, i, lora)
        return x

    # ---- public API ---------------------------------------------------
    def forward(self, ids: np.ndarray):
        h = self._forward(self.lora, mx.array(ids))
        mx.eval(h)
        return h

    def grads(self, ids: np.ndarray, grad_h: np.ndarray) -> list:
        """VJP of Stage 0 w.r.t. the LoRA factors, given dL/dH_K."""
        ids_mx = mx.array(ids)
        _, vjps = mx.vjp(lambda *ps: [self._forward(list(ps), ids_mx)], self.lora, [mx.array(grad_h)])
        mx.eval(vjps)
        return list(vjps)

    def adamw_step(self, grads: list) -> None:
        """Same arithmetic as torch.optim.AdamW(foreach=False)."""
        b1, b2, eps = 0.9, 0.999, 1e-8
        self.t += 1
        bc1, bc2 = 1 - b1**self.t, 1 - b2**self.t
        new = []
        for i, (p, g) in enumerate(zip(self.lora, grads)):
            p = p * (1 - self.lr * self.wd)
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            denom = mx.sqrt(self.v[i]) / math.sqrt(bc2) + eps
            new.append(p - (self.lr / bc1) * self.m[i] / denom)
        self.lora = new
        mx.eval(self.lora, self.m, self.v)

    def lora_numpy(self) -> dict[str, np.ndarray]:
        return {n: np.array(p) for n, p in zip(self.lora_names, self.lora)}


def main(argv: list[str] | None = None) -> None:
    from model_parts import add_model_args, config_from_args, make_batch
    from stage0_client import Stage1Client

    p = argparse.ArgumentParser(description="Split-LoRA Stage 0 on MLX (toy model)")
    p.add_argument("--url", default="http://127.0.0.1:8100")
    p.add_argument("--wire", choices=tuple(protocol.WIRE_DTYPES), default="fp32")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-2)
    add_model_args(p)
    a = p.parse_args(argv)
    cfg = config_from_args(a)
    k = a.split_k or cfg.n_layers // 2
    st = Stage0MLX(cfg, k, lr=a.lr)
    cli = Stage1Client(a.url)
    print(json.dumps({"backend": "mlx", "device": str(mx.default_device()), "stage1_health": cli.health()}), flush=True)
    for s in range(a.steps):
        ids, labels = (t.numpy() for t in make_batch(cfg, a.batch, a.seq, s))
        t0 = time.perf_counter()
        h = st.forward(ids)
        frame = protocol.encode(
            {"h": np.array(h), "labels": labels.astype(np.int64)}, {"wire": a.wire, "fingerprint": cfg.fingerprint(), "step": True}, wire=a.wire
        )
        t1 = time.perf_counter()
        tensors, meta = protocol.decode(cli.post_step(frame))
        t2 = time.perf_counter()
        st.adamw_step(st.grads(ids, tensors["grad_h"].astype(np.float32)))
        t3 = time.perf_counter()
        print(json.dumps({"step": s, "loss": meta["loss"], "fwd_ms": (t1 - t0) * 1e3, "rtt_ms": (t2 - t1) * 1e3, "vjp_adamw_ms": (t3 - t2) * 1e3}), flush=True)


if __name__ == "__main__":
    main()
