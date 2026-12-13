"""3-way split: a middle stage that is a server upstream and a client downstream.

    Stage0 (client) --H_K1--> Middle (layers K1..K2-1) --H_K2--> Tail (K2..N-1 + head)
                    <-dL/dH_K1--                      <-dL/dH_K2--

``RemoteTail`` is a ``torch.autograd.Function``: its forward ships ``H`` to
the next stage, which runs forward + backward at once and returns the loss
and ``dL/dH``. The gradient is stashed and replayed in this function's
backward. So the middle stage's normal ``(loss * scale).backward()`` (the
code in ``stage1_server.Stage1Service``) runs its own LoRA backward and
yields ``dL/dH_K1`` for the stage before it. The relay is serial: there is
no micro-batch overlap (no pipeline schedule), see RFC-03 on the bubble.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

import protocol
from stage0_client import Stage1Client


class _RemoteTailFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, labels: torch.Tensor, tail: "RemoteTail") -> torch.Tensor:  # type: ignore[override]
        meta = dict(tail.request_meta)
        scale = float(meta.get("loss_scale", 1.0))
        frame = protocol.encode(
            {"h": h.detach().to(torch.float16 if tail.wire == "fp16" else torch.float32).cpu().numpy(), "labels": labels.cpu().numpy().astype(np.int64)},
            {**meta, "fingerprint": tail.fingerprint, "wire": tail.wire},
            wire=tail.wire,
        )
        tensors, rmeta = protocol.decode(tail.client.post_step(frame))
        tail.last_meta = rmeta
        # downstream returned d(scale * loss)/dh; store d(loss)/dh
        ctx.save_for_backward(torch.from_numpy(tensors["grad_h"]).to(h.device).to(h.dtype) / scale)
        return h.new_tensor(float(rmeta["loss"]))

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):  # type: ignore[override]
        (g,) = ctx.saved_tensors
        return g * grad_loss, None, None


class RemoteTail(nn.Module):
    def __init__(self, url: str, fingerprint: str, wire: str = "fp32"):
        super().__init__()
        self.client = Stage1Client(url)
        self.fingerprint = fingerprint
        self.wire = wire
        self.request_meta: dict = {}
        self.last_meta: dict = {}

    def forward(self, h: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return _RemoteTailFn.apply(h, labels, self)


class MiddleStage(nn.Module):
    """Layers [start, end) of the toy model followed by a RemoteTail."""

    def __init__(self, layers: nn.ModuleDict, tail: RemoteTail):
        super().__init__()
        self.layers = layers
        self.tail = tail

    def set_request_meta(self, meta: dict) -> None:
        # forward step flag and loss scale downstream; wire is per-hop
        self.tail.request_meta = {k: meta[k] for k in ("step", "loss_scale") if k in meta}

    def forward(self, h: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        for layer in self.layers.values():
            h = layer(h)
        return self.tail(h, labels)
