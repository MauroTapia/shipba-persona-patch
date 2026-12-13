"""Chain orchestration: a server-side ``StageNode`` (middle relay or last stage) and the
Stage-0 driver ``ChainHead``.

One training micro-step through a 3-node chain::

    Stage 0 (ChainHead)          Stage 1 (StageNode, middle)       Stage 2 (StageNode, last)
    H1 = f0(ids)  ---- /step ---> H2 = f1(H1) ------- /step ------> loss = f2(H2, labels)
                                                                     backward -> g2 = dL/dH2
                  <--- g1, loss - g1 = VJP_f1(g2)  <------ g2, loss --
    VJP_f0(g1)                     (LoRA grads of stage 1 accumulate)
    AdamW if meta.step             AdamW if meta.step                AdamW if meta.step

``meta`` carries ``step`` (last micro-batch of the accumulation window),
``loss_scale`` (1/grad_accum), ``lr`` (Stage 0 owns the schedule), ``at_layer``
(the layer index the receiver must start at) and ``fingerprint`` (model
architecture). Labels travel with the activations untouched.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

import numpy as np

from . import adapters, protocol
from .stages.base import Segment
from .transport import Client, MismatchError, ReplayCache, new_req_id


def _encode_h(h: np.ndarray, labels: np.ndarray | None, meta: dict, wire: str) -> bytes:
    t = {"h": h}
    if labels is not None:
        t["labels"] = np.asarray(labels, dtype=np.int64)
    return protocol.encode(t, {**meta, "wire": wire}, wire=wire)


class _Downstream:
    def __init__(self, seg: Segment, url: str | None, token: str, wire: str, stage: int, timeout: float, retries: int):
        self.seg = seg
        self.client = Client(url, token, timeout=timeout, retries=retries) if url else None
        self.wire = wire
        self.stage = stage

    def meta(self, **kw: Any) -> dict:
        return {"at_layer": self.seg.spec.b, "fingerprint": self.seg.spec.fingerprint, "from_stage": self.stage, **kw}

    def step(self, h: np.ndarray, labels: np.ndarray, **meta: Any) -> tuple[np.ndarray | None, dict, int, int]:
        frame = _encode_h(h, labels, self.meta(**meta), self.wire)
        resp = self.client.step(frame)
        tensors, rmeta = protocol.decode(resp)
        return tensors.get("grad_h"), rmeta, len(frame), len(resp)

    def forward(self, h: np.ndarray, **meta: Any) -> tuple[dict, dict]:
        return protocol.decode(self.client.forward(_encode_h(h, None, self.meta(**meta), self.wire)))


class StageNode:
    """Server side of a stage. Middle relay if it has a next URL, else the last stage."""

    def __init__(
        self,
        seg: Segment,
        stage: int,
        next_url: str | None = None,
        token: str = "",
        wire: str = "fp32",
        save_dir: str | None = None,
        timeout: float = 900.0,
        retries: int = 4,
        name: str | None = None,
        on_event: Callable[[dict], None] | None = None,
    ):
        if next_url is None and not seg.spec.is_last:
            raise ValueError(f"stage {stage} owns layers {seg.spec.a}:{seg.spec.b} of {seg.spec.n_layers}; without --next-url it must end at layer {seg.spec.n_layers}")
        if next_url is not None and seg.spec.is_last:
            raise ValueError(f"stage {stage} already ends at the last layer; drop --next-url")
        self.seg = seg
        self.stage = stage
        self.down = _Downstream(seg, next_url, token, wire, stage, timeout, retries)
        self.save_dir = save_dir
        self.name = name
        self.on_event = on_event
        self.lock = threading.Lock()
        self.replay = ReplayCache()
        self.requests = 0
        self.opt_steps = 0
        self.skipped = 0
        self.last_ms: float | None = None
        self.t0 = time.time()

    @property
    def is_last(self) -> bool:
        return self.down.client is None

    def health(self) -> dict:
        d = {
            "ok": True,
            "stage": self.stage,
            "name": self.name,
            "role": "last" if self.is_last else "middle",
            **self.seg.info(),
            "requests": self.requests,
            "opt_steps": self.opt_steps,
            "skipped_steps": self.skipped,
            "last_server_ms": self.last_ms,
            "uptime_s": round(time.time() - self.t0, 1),
        }
        if self.down.client is not None:
            d["next_url"] = self.down.client.url
            try:
                d["next"] = self.down.client.health()
            except Exception as exc:  # report, don't fail
                d["next"] = {"ok": False, "url": self.down.client.url, "error": str(exc)}
        return d

    def _check(self, meta: dict) -> None:
        at = meta.get("at_layer")
        if at is not None and int(at) != self.seg.spec.a:
            raise MismatchError(f"stage {self.stage} starts at layer {self.seg.spec.a} but the previous stage ends at layer {at}; fix --layers")
        fp = meta.get("fingerprint")
        if fp and self.seg.spec.fingerprint and fp != self.seg.spec.fingerprint:
            raise MismatchError(f"model fingerprint mismatch: upstream {fp} != this stage {self.seg.spec.fingerprint} (different model/config?)")

    # ---- training --------------------------------------------------------
    def handle_step(self, frame: bytes) -> bytes:
        tensors, meta = protocol.decode(frame)
        rid = meta.get("req_id")
        cached = self.replay.get(rid)
        if cached is not None:
            return cached
        with self.lock:
            cached = self.replay.get(rid)
            if cached is not None:
                return cached
            self._check(meta)
            t0 = time.perf_counter()
            h, labels = tensors["h"], tensors["labels"]
            hops: list = []
            if meta.get("eval"):
                if self.is_last:
                    loss = self.seg.eval_loss(h, labels)
                else:
                    out = self.seg.infer(h, op="full")
                    _, rmeta, _, _ = self.down.step(out, labels, eval=True, req_id=f"{rid}.{self.stage}" if rid else None)
                    loss, hops = rmeta["loss"], rmeta.get("hops", [])
                ms = (time.perf_counter() - t0) * 1e3
                resp = protocol.encode({}, {"loss": loss, "eval": True, "hops": [{"stage": self.stage, "server_ms": ms}, *hops]})
                self.replay.put(rid, resp)
                self._emit({"event": "eval", "loss": loss, "server_ms": round(ms, 2)})
                return resp
            scale = float(meta.get("loss_scale", 1.0))
            down_ms = 0.0
            if self.is_last:
                loss, g = self.seg.loss_backward(h, labels, scale)
            else:
                out, ctx = self.seg.forward_train(h)
                td = time.perf_counter()
                g_out, rmeta, _, _ = self.down.step(
                    out, labels, step=bool(meta.get("step", True)), loss_scale=scale, lr=meta.get("lr"), req_id=f"{rid}.{self.stage}" if rid else None
                )
                down_ms = (time.perf_counter() - td) * 1e3
                if not rmeta.get("finite", True):
                    self.seg.mark_bad()
                g = self.seg.backward(ctx, g_out, scale)
                loss, hops = float(rmeta["loss"]), rmeta.get("hops", [])
            finite = not getattr(self.seg, "_bad", False)
            stepped = None
            if meta.get("step", True):
                stepped = self.seg.step(meta.get("lr"))
                if stepped:
                    self.opt_steps += 1
                else:
                    self.skipped += 1
            self.requests += 1
            ms = (time.perf_counter() - t0) * 1e3
            self.last_ms = ms
            # self_ms: this machine's own compute (forward + backward + AdamW), without the downstream round trip
            hop = {"stage": self.stage, "name": self.name, "server_ms": round(ms, 2), "self_ms": round(ms - down_ms, 2), "stepped": stepped, "opt_steps": self.opt_steps}
            resp = protocol.encode({"grad_h": g}, {"loss": loss, "finite": finite, "hops": [hop, *hops], "opt_step": self.opt_steps}, wire="fp32")
            self.replay.put(rid, resp)
            self._emit({"event": "step", "loss": loss, "shape": list(h.shape), "bytes_in": len(frame), "step": bool(meta.get("step", True)), **hop})
            return resp

    def _emit(self, ev: dict) -> None:
        if self.on_event is not None:
            try:
                self.on_event(ev)
            except Exception:  # logging must never break a training step
                pass

    # ---- inference -------------------------------------------------------
    def handle_forward(self, frame: bytes) -> bytes:
        tensors, meta = protocol.decode(frame)
        op, sid = meta.get("op", "full"), meta.get("sid")
        rid = meta.get("req_id")
        cached = self.replay.get(rid)
        if cached is not None:
            return cached
        with self.lock:
            if op == "end":
                self.seg.end_session(sid)
                if not self.is_last:
                    self.down.forward(np.zeros((1, 1, 1), np.float32), op="end", sid=sid)
                return protocol.encode({}, {"ok": True})
            self._check(meta)
            out = self.seg.infer(tensors["h"], sid=sid, op=op)
            if self.is_last:
                resp = protocol.encode({"token": np.argmax(out, axis=-1).astype(np.int64)}, {"op": op})
            else:
                rt, rmeta = self.down.forward(out, op=op, sid=sid, req_id=f"{rid}.{self.stage}" if rid else None)
                resp = protocol.encode(rt, rmeta)
            self.replay.put(rid, resp)
            return resp

    # ---- admin -----------------------------------------------------------
    def handle_admin(self, obj: dict) -> dict:
        op = obj.get("op")
        with self.lock:
            # A downstream stage only ever reads or writes its own --save-dir. The
            # "dir"/"dirs" the caller sends are paths on the caller's disk, not ours:
            # honoring them would let whoever holds the token pick a folder here.
            if op == "save":
                mine = adapters.save_stage(self.seg, self.save_dir or "adapters", self.stage)
            elif op == "load":
                mine = adapters.load_stage(self.seg, self.save_dir or "adapters", self.stage)
            elif op == "zero_grad":
                self.seg.zero_grad()
                mine = {"ok": True}
            else:
                raise KeyError(f"unknown admin op {op!r}")
        out = [mine]
        if not self.is_last:
            out += self.down.client.admin(obj)["stages"]
        return {"stages": out}


class ChainHead:
    """Stage 0: owns the data, the LR schedule, the embedding and layers [0, K)."""

    def __init__(self, seg: Segment, next_url: str, token: str, wire: str = "fp32", timeout: float = 900.0, retries: int = 4):
        if not seg.spec.is_first:
            raise ValueError("stage 0 must start at layer 0 (--layers 0:K)")
        self.seg = seg
        self.down = _Downstream(seg, next_url, token, wire, 0, timeout, retries)
        self.opt_steps = 0
        self.skipped = 0

    def health(self) -> dict:
        return self.down.client.health()

    def train_micro(self, ids: np.ndarray, labels: np.ndarray, step: bool = True, loss_scale: float = 1.0, lr: float | None = None) -> dict:
        t0 = time.perf_counter()
        out, ctx = self.seg.forward_train(ids)
        t1 = time.perf_counter()
        g, rmeta, up, down = self.down.step(out, labels, step=step, loss_scale=loss_scale, lr=lr, req_id=new_req_id())
        t2 = time.perf_counter()
        if not rmeta.get("finite", True):
            self.seg.mark_bad()
        self.seg.backward(ctx, g, loss_scale)
        stepped = None
        if step:
            stepped = self.seg.step(lr)
            self.opt_steps += int(stepped)
            self.skipped += int(not stepped)
        t3 = time.perf_counter()
        return {
            "loss": float(rmeta["loss"]),
            "finite": bool(rmeta.get("finite", True)),
            "stepped": stepped,
            "fwd_ms": round((t1 - t0) * 1e3, 2),
            "rtt_ms": round((t2 - t1) * 1e3, 2),
            "bwd_ms": round((t3 - t2) * 1e3, 2),
            "bytes_up": up,
            "bytes_down": down,
            "hops": rmeta.get("hops", []),
        }

    def eval_loss(self, ids: np.ndarray, labels: np.ndarray) -> float:
        out = self.seg.infer(ids, op="full")
        _, rmeta, _, _ = self.down.step(out, labels, eval=True, req_id=new_req_id())
        return float(rmeta["loss"])

    def next_token(self, ids: np.ndarray, op: str, sid: str | None) -> np.ndarray:
        out = self.seg.infer(ids, sid=sid, op=op)
        tensors, _ = self.down.forward(out, op=op, sid=sid, req_id=new_req_id())
        return tensors["token"]

    def generate(self, prompt_ids: list[int], max_new_tokens: int, eos_ids: tuple[int, ...] = (), use_cache: bool = True) -> list[int]:
        """Greedy decoding across the chain. With cache each hop keeps per-session KV state."""
        toks = list(prompt_ids)
        new: list[int] = []
        sid = uuid.uuid4().hex[:12] if use_cache else None
        try:
            for i in range(max_new_tokens):
                if use_cache:
                    x = np.array([toks], np.int64) if i == 0 else np.array([[toks[-1]]], np.int64)
                    t = int(self.next_token(x, "start" if i == 0 else "next", sid)[0])
                else:
                    t = int(self.next_token(np.array([toks], np.int64), "full", None)[0])
                toks.append(t)
                new.append(t)
                if t in eos_ids:
                    break
        finally:
            if use_cache:
                self.seg.end_session(sid)
                try:
                    self.down.forward(np.zeros((1, 1, 1), np.float32), op="end", sid=sid)
                except Exception:
                    pass
        return new

    def save(self, directory: str) -> dict:
        """Save Stage 0 locally and ask every downstream stage to save on its own disk."""
        mine = adapters.save_stage(self.seg, directory, 0)
        rest = self.down.client.admin({"op": "save", "dir": directory})["stages"]
        return {"stages": [mine, *rest]}

    def load(self, directory: str, remote: bool = False) -> dict:
        mine = adapters.load_stage(self.seg, directory, 0)
        out = [mine]
        if remote:
            out += self.down.client.admin({"op": "load", "dir": directory})["stages"]
        return {"stages": out}


def generate_local(seg: Segment, prompt_ids: list[int], max_new_tokens: int, eos_ids: tuple[int, ...] = (), use_cache: bool = False) -> list[int]:
    """Unsplit reference: a single segment that owns every layer."""
    assert seg.spec.is_first and seg.spec.is_last
    toks, new = list(prompt_ids), []
    sid = "local"
    for i in range(max_new_tokens):
        if use_cache:
            x = np.array([toks], np.int64) if i == 0 else np.array([[toks[-1]]], np.int64)
            logits = seg.infer(x, sid=sid, op="start" if i == 0 else "next")
        else:
            logits = seg.infer(np.array([toks], np.int64), op="full")
        t = int(np.argmax(logits, axis=-1)[0])
        toks.append(t)
        new.append(t)
        if t in eos_ids:
            break
    seg.end_session(sid)
    return new
