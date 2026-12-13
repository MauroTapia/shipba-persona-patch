"""MLX segments (Apple Silicon; also runs on Linux with ``pip install "mlx[cpu]"``).

Backward is ``mx.vjp`` with the received cotangent, as in the live
MacBook M5 run: ``forward_train`` only evaluates ``H_b`` and keeps the
input; ``backward`` re-runs the forward inside ``mx.vjp`` once ``dL/dH_b``
arrives. Each layer is wrapped in ``mx.checkpoint`` (via
``nn.utils.checkpoint``), so only layer inputs stay alive during the VJP.

Two model sources share the machinery:

* ``ToyMLXSegment``: the deterministic toy (same numpy weights as the torch toy).
* ``MLXLMSegment``: an ``mlx_lm`` checkpoint (e.g. ``mlx-community/Qwen3.8-27B-4bit``),
  loaded lazily with only layers ``[a, b)`` (+ embed / norm / lm_head) materialized.
"""

from __future__ import annotations

import functools
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn

    MLX_AVAILABLE = True
except ImportError:  # pragma: no cover
    mx = None
    nn = None
    MLX_AVAILABLE = False

from .. import hf_keys, toy
from .base import IGNORE, Segment, SegmentSpec

MLX_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")


def _require() -> None:
    if not MLX_AVAILABLE:
        raise RuntimeError('mlx is not installed. On Apple Silicon: pip install "split-lora[mlx]"; on Linux CPU: pip install "mlx[cpu]"')


if MLX_AVAILABLE:

    class LoRA(nn.Module):
        """Wraps nn.Linear / nn.QuantizedLinear. PEFT layout, factors in fp32."""

        def __init__(self, base: Any, a: np.ndarray, b: np.ndarray, scale: float):
            super().__init__()
            self.base = base
            self.scale = scale
            self.lora_A = mx.array(a)
            self.lora_B = mx.array(b)

        def __call__(self, x):
            y = self.base(x)
            z = (x.astype(mx.float32) @ self.lora_A.T) @ self.lora_B.T
            return y + (self.scale * z).astype(y.dtype)

    class _Lin(nn.Module):
        def __init__(self, w: np.ndarray):
            super().__init__()
            self.weight = mx.array(w)

        def __call__(self, x):
            return x @ self.weight.T

    def _rms(x, w, eps=1e-6):
        return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps) * w

    class ToyBlockMLX(nn.Module):
        def __init__(self, cfg: toy.ToyConfig, i: int, w: dict[str, np.ndarray]):
            super().__init__()
            self.cfg = cfg
            p = f"layers.{i}"
            self.norm1 = mx.array(w[f"{p}.norm1.weight"])
            self.norm2 = mx.array(w[f"{p}.norm2.weight"])
            for name in toy.PROJ:
                setattr(self, name, _Lin(w[f"{p}.{name}.weight"]))

        def __call__(self, x, mask=None, cache=None):
            c = self.cfg
            b, t, d = x.shape
            h = _rms(x, self.norm1)

            def heads(z):
                return z.reshape(b, t, c.n_heads, c.head_dim).transpose(0, 2, 1, 3)

            q, k, v = heads(self.q_proj(h)), heads(self.k_proj(h)), heads(self.v_proj(h))
            past = 0
            if cache is not None:
                if "k" in cache:
                    past = cache["k"].shape[2]
                    k = mx.concatenate([cache["k"], k], axis=2)
                    v = mx.concatenate([cache["v"], v], axis=2)
                cache["k"], cache["v"] = k, v
            att = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(c.head_dim)
            qpos = mx.arange(past, past + t)[:, None]
            kpos = mx.arange(past + t)[None, :]
            att = mx.where(kpos > qpos, mx.array(-float("inf")), att)
            att = mx.softmax(att, axis=-1)
            o = (att @ v).transpose(0, 2, 1, 3).reshape(b, t, d)
            x = x + self.o_proj(o)
            h = _rms(x, self.norm2)
            g = self.gate_proj(h)
            return x + self.down_proj(g * mx.sigmoid(g) * self.up_proj(h))


def _on_worker(fn):
    """Run on the segment's single MLX thread (MLX streams are thread-local; HTTP handlers are not)."""

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if threading.get_ident() == self._worker_ident:
            return fn(self, *args, **kwargs)
        return self._worker.submit(fn, self, *args, **kwargs).result()

    return wrapper


class MLXSegment(Segment):
    backend = "mlx"

    def __init__(self, spec: SegmentSpec, lr: float = 1e-4, weight_decay: float = 0.0, grad_ckpt: bool = True):
        _require()
        self.spec = spec
        self.lr, self.wd = lr, weight_decay
        self.grad_ckpt = grad_ckpt
        self.layers: list[tuple[int, Any]] = []  # (global index, module)
        self.lora: dict[str, Any] = {}
        self._sessions: dict[str, tuple[Any, int]] = {}
        self._bad = False
        self.dtype = mx.float32 if MLX_AVAILABLE else None
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
        self._worker_ident = self._worker.submit(threading.get_ident).result()

    def info(self) -> dict[str, Any]:
        d = super().info()
        d["device"] = "metal" if mx.default_device() == mx.gpu else "cpu"
        try:
            d["mlx_peak_GiB"] = round(mx.get_peak_memory() / 2**30, 3)
        except Exception:
            pass
        return d

    # -- subclass hooks --
    def _embed(self, ids, offset: int):
        raise NotImplementedError

    def _head(self, h):
        raise NotImplementedError

    def _call_layer(self, layer, h, cache):
        raise NotImplementedError

    def _new_cache(self) -> list:
        raise NotImplementedError

    # -- setup helpers --
    def _wrap(self, parent, attr: str, canonical: str, out_dim: int, in_dim: int) -> None:
        a, b = toy.lora_init(canonical, out_dim, in_dim, self.spec.lora_r, self.spec.seed, self.spec.lora_b_std)
        mod = LoRA(getattr(parent, attr), a, b, self.spec.lora_alpha / self.spec.lora_r)
        setattr(parent, attr, mod)
        self.lora[canonical] = mod

    def _finish_setup(self) -> None:
        for _, layer in self.layers:
            layer.freeze()
        for mod in self.lora.values():
            mod.unfreeze(keys=["lora_A", "lora_B"], recurse=False)
        self.names = [f"{n}.{w}" for n in sorted(self.lora) for w in ("lora_A", "lora_B")]
        self.params = [getattr(self.lora[n.rsplit(".", 1)[0]], n.rsplit(".", 1)[1]) for n in self.names]
        self.m = [mx.zeros_like(p) for p in self.params]
        self.v = [mx.zeros_like(p) for p in self.params]
        self.t = 0
        self.grads: list | None = None
        mx.eval(self.params, self.m, self.v)

    def _assign(self, arrays) -> None:
        for n, arr in zip(self.names, arrays):
            mod, w = n.rsplit(".", 1)
            setattr(self.lora[mod], w, arr)

    # -- core functions --
    def _body(self, h, cache=None, ckpt: bool = False):
        for j, (_, layer) in enumerate(self.layers):
            c = None if cache is None else cache[j]
            if ckpt and self.grad_ckpt:
                h = nn.utils.checkpoint(layer, lambda x, _l=layer: self._call_layer(_l, x, None))(h)
            else:
                h = self._call_layer(layer, h, c)
        return h

    def _input(self, x, offset: int = 0):
        if self.spec.is_first:
            return self._embed(mx.array(np.asarray(x, dtype=np.int64).astype(np.int32)), offset)
        return mx.array(np.asarray(x, dtype=np.float32)).astype(self.dtype)

    @staticmethod
    def _loss(logits, labels):
        lab = labels.reshape(-1)
        lg = logits.reshape(-1, logits.shape[-1]).astype(mx.float32)
        sel = lab != IGNORE
        n = mx.maximum(sel.sum(), 1)
        safe = mx.where(sel, lab, 0)
        ce = mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, safe[:, None], axis=-1)[:, 0]
        return mx.where(sel, ce, 0.0).sum() / n

    @staticmethod
    def _np(a) -> np.ndarray:
        return np.array(a.astype(mx.float32))

    def _accum(self, grads) -> None:
        self.grads = list(grads) if self.grads is None else [g0 + g for g0, g in zip(self.grads, grads)]
        mx.eval(self.grads)

    def _finite(self, *arrs) -> bool:
        return all(bool(mx.all(mx.isfinite(a)).item()) for a in arrs)

    # -- training --
    @_on_worker
    def forward_train(self, x: np.ndarray):
        h = self._body(self._input(x))
        mx.eval(h)
        return self._np(h), x

    @_on_worker
    def backward(self, ctx, g_out: np.ndarray, loss_scale: float = 1.0):
        x = ctx
        h0 = self._input(x)
        cot = mx.array(np.asarray(g_out, dtype=np.float32))
        n = len(self.params)
        if self.spec.is_first:

            def f(*ps):
                self._assign(ps)
                return [self._body(h0, ckpt=True)]

            _, vjps = mx.vjp(f, self.params, [cot.astype(self.dtype)])
            g_in = None
        else:

            def f(*args):
                self._assign(args[:n])
                return [self._body(args[n], ckpt=True)]

            _, vjps = mx.vjp(f, [*self.params, h0], [cot.astype(self.dtype)])
            g_in = vjps[n]
        self._assign(self.params)
        self._accum(vjps[:n])
        if g_in is None:
            return None
        g = self._np(g_in)
        if not np.isfinite(g).all():
            self._bad = True
            g = np.zeros_like(g)
        return g

    @_on_worker
    def loss_backward(self, x: np.ndarray, labels: np.ndarray, loss_scale: float = 1.0):
        h0 = self._input(x)
        lab = mx.array(np.asarray(labels, dtype=np.int64).astype(np.int32))
        n = len(self.params)
        first = self.spec.is_first

        def f(*args):
            self._assign(args[:n])
            h = h0 if first else args[n]
            return [self._loss(self._head(self._body(h, ckpt=True)), lab)]

        primals = list(self.params) if first else [*self.params, h0]
        outs, vjps = mx.vjp(f, primals, [mx.array(float(loss_scale))])
        self._assign(self.params)
        self._accum(vjps[:n])
        loss = float(outs[0].item())
        if not math.isfinite(loss):
            self._bad = True
        if first:
            return loss, None
        g = self._np(vjps[n])
        if not np.isfinite(g).all():
            self._bad = True
            g = np.zeros_like(g)
        return loss, g

    @_on_worker
    def eval_loss(self, x: np.ndarray, labels: np.ndarray) -> float:
        lab = mx.array(np.asarray(labels, dtype=np.int64).astype(np.int32))
        out = self._loss(self._head(self._body(self._input(x))), lab)
        return float(out.item())

    @_on_worker
    def step(self, lr: float | None = None) -> bool:
        """Same arithmetic as torch.optim.AdamW(foreach=False)."""
        ok = not self._bad and self.grads is not None and self._finite(*self.grads)
        if ok:
            lr = self.lr if lr is None else lr
            b1, b2, eps = 0.9, 0.999, 1e-8
            self.t += 1
            bc1, bc2 = 1 - b1**self.t, 1 - b2**self.t
            new = []
            for i, (p, g) in enumerate(zip(self.params, self.grads)):
                p = p * (1 - lr * self.wd)
                self.m[i] = b1 * self.m[i] + (1 - b1) * g
                self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
                denom = mx.sqrt(self.v[i]) / math.sqrt(bc2) + eps
                new.append(p - (lr / bc1) * self.m[i] / denom)
            self.params = new
            self._assign(self.params)
            mx.eval(self.params, self.m, self.v)
        self.zero_grad()
        return ok

    @_on_worker
    def zero_grad(self) -> None:
        self.grads = None
        self._bad = False

    # -- inference --
    @_on_worker
    def infer(self, x: np.ndarray, sid: str | None = None, op: str = "full") -> np.ndarray:
        if op == "full":
            cache, offset = None, 0
        else:
            if op == "start" or sid not in self._sessions:
                self._sessions[sid] = (self._new_cache(), 0)
            cache, offset = self._sessions[sid]
        h = self._input(x, offset)
        out = self._body(h, cache)
        if op != "full":
            self._sessions[sid] = (cache, offset + h.shape[1])
        if self.spec.is_last:
            out = self._head(out[:, -1:])[:, -1]
        mx.eval(out)
        return self._np(out)

    @_on_worker
    def end_session(self, sid: str) -> None:
        self._sessions.pop(sid, None)

    # -- adapters --
    @_on_worker
    def lora_state(self) -> dict[str, np.ndarray]:
        return {n: self._np(p).copy() for n, p in zip(self.names, self.params)}

    @_on_worker
    def lora_grads(self) -> dict[str, np.ndarray]:
        return {} if self.grads is None else {n: self._np(g).copy() for n, g in zip(self.names, self.grads)}

    @_on_worker
    def load_lora_state(self, state: dict[str, np.ndarray]) -> None:
        if set(state) != set(self.names):
            missing, extra = sorted(set(self.names) - set(state))[:3], sorted(set(state) - set(self.names))[:3]
            raise ValueError(f"adapter keys do not match this stage (missing {missing}, unexpected {extra})")
        for i, n in enumerate(self.names):
            if tuple(state[n].shape) != tuple(self.params[i].shape):
                raise ValueError(f"shape mismatch for {n}")
        self.params = [mx.array(np.asarray(state[n], dtype=np.float32)) for n in self.names]
        self._assign(self.params)
        mx.eval(self.params)


class ToyMLXSegment(MLXSegment):
    def __init__(self, cfg: toy.ToyConfig, a: int, b: int, lora_r: int = 4, lora_alpha: float = 8.0, lora_b_std: float = 0.0, lr: float = 1e-2, grad_ckpt: bool = True):
        spec = SegmentSpec(a, b, cfg.n_layers, lora_r, lora_alpha, cfg.seed, lora_b_std, toy.PROJ, "toy", cfg.fingerprint(), {"toy": cfg.__dict__})
        spec.validate()
        super().__init__(spec, lr=lr, grad_ckpt=grad_ckpt)
        self.cfg = cfg
        w = toy.stage_weights(cfg, a, b)
        for i in range(a, b):
            blk = ToyBlockMLX(cfg, i, w)
            for name in toy.PROJ:
                o, n = cfg.proj_shape(name)
                self._wrap(blk, name, f"layers.{i}.{name}", o, n)
            self.layers.append((i, blk))
        if spec.is_first:
            self.tok, self.pos = mx.array(w["embed.tok"]), mx.array(w["embed.pos"])
        if spec.is_last:
            self.norm, self.lm_head = mx.array(w["norm.weight"]), mx.array(w["lm_head.weight"])
        self._finish_setup()

    def _embed(self, ids, offset: int):
        return self.tok[ids] + self.pos[offset : offset + ids.shape[1]]

    def _head(self, h):
        return _rms(h, self.norm) @ self.lm_head.T

    def _call_layer(self, layer, h, cache):
        return layer(h, cache=cache)

    def _new_cache(self) -> list:
        return [{} for _ in self.layers]


class MLXLMSegment(MLXSegment):
    """A slice of an mlx_lm model. Works for Llama/Qwen2/Qwen3 and the hybrid Qwen3.5/3.8 family."""

    def __init__(
        self,
        model_dir: str | Path,
        a: int,
        b: int,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        targets: tuple[str, ...] = MLX_TARGETS,
        lr: float = 2e-4,
        seed: int = 1234,
        lora_b_std: float = 0.0,
        grad_ckpt: bool = True,
    ):
        _require()
        from mlx_lm.utils import load_model

        model_dir = Path(model_dir)
        raw = hf_keys.load_json(model_dir / "config.json")
        n = hf_keys.num_layers(raw)
        spec = SegmentSpec(a, b, n, lora_r, lora_alpha, seed, lora_b_std, tuple(targets), model_dir.name, hf_keys.config_fingerprint(raw))
        spec.validate()
        super().__init__(spec, lr=lr, grad_ckpt=grad_ckpt)
        model, _ = load_model(model_dir, lazy=True, strict=False)
        lm = getattr(model, "language_model", model)
        inner = lm.model
        all_layers = list(inner.layers)
        if len(all_layers) != n:
            raise ValueError(f"model has {len(all_layers)} layers, config says {n}")
        self.inner = inner
        self.lm_head = getattr(lm, "lm_head", None)
        self.tied = self.lm_head is None
        self.embed_tokens = inner.embed_tokens if (spec.is_first or (spec.is_last and self.tied)) else None
        self.norm = inner.norm if spec.is_last else None
        self.layers = [(i, all_layers[i]) for i in range(a, b)]
        inner.layers = []  # drop the other layers (never materialized: lazy)
        if not spec.is_first and not self.tied:
            inner.embed_tokens = None
        found = set()
        for gi, layer in self.layers:
            for path, mod in list(layer.named_modules()):
                for cname, child in list(mod.children().items()):
                    if cname in targets and isinstance(child, (nn.Linear, nn.QuantizedLinear)):
                        o, i_dim = child.weight.shape
                        if isinstance(child, nn.QuantizedLinear):
                            i_dim = i_dim * 32 // child.bits
                        canon = f"layers.{gi}." + (f"{path}." if path else "") + cname
                        self._wrap(mod, cname, canon, o, i_dim)
                        found.add(cname)
        if not found:
            raise ValueError(f"none of the LoRA targets {targets} exist in layers {a}:{b}")
        self.spec.targets = tuple(t for t in targets if t in found)
        p0 = self.layers[0][1]
        self.dtype = p0.input_layernorm.weight.dtype if hasattr(p0, "input_layernorm") else mx.float32
        self._finish_setup()
        to_eval = [layer.parameters() for _, layer in self.layers]
        if self.embed_tokens is not None:
            to_eval.append(self.embed_tokens.parameters())
        if self.norm is not None:
            to_eval.append(self.norm.parameters())
        if self.lm_head is not None and spec.is_last:
            to_eval.append(self.lm_head.parameters())
        mx.eval(to_eval)

    def _embed(self, ids, offset: int):
        return self.embed_tokens(ids)

    def _head(self, h):
        h = self.norm(h)
        return self.embed_tokens.as_linear(h) if self.tied else self.lm_head(h)

    def _call_layer(self, layer, h, cache):
        from mlx_lm.models.base import create_attention_mask, create_ssm_mask

        if getattr(layer, "is_linear", False):
            # mlx_lm runs the gated-delta update with a Metal kernel in eval mode, and that kernel has no vjp.
            # Training mode selects its differentiable ops path. Keep the fast kernel for cached generation only.
            train = cache is None
            if layer.training != train:
                layer.train(train)
            mask = create_ssm_mask(h, cache)
        else:
            mask = create_attention_mask(h, cache)
        return layer(h, mask=mask, cache=cache)

    def _new_cache(self) -> list:
        from mlx_lm.models.cache import ArraysCache, KVCache

        return [ArraysCache(size=2) if getattr(layer, "is_linear", False) else KVCache() for _, layer in self.layers]

    def info(self) -> dict[str, Any]:
        d = super().info()
        d["targets"] = list(self.spec.targets)
        return d
