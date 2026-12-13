"""PyTorch segments: the toy model (CPU, tests) and real Hugging Face checkpoints (CUDA/NF4 or CPU).

Backward is plain autograd: the segment keeps its graph between
``forward_train`` and ``backward`` (one request at a time).

fp16 compute (Kaggle T4): a static ``grad_scale`` multiplies every backward
seed and is divided out of the LoRA grads and of ``dL/dH_a`` before they
leave the machine, so the wire always carries the unscaled gradient in fp32.
A non-finite micro-step skips the optimizer step on every stage.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .. import hf_keys, toy
from .base import IGNORE, Segment, SegmentSpec

HF_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")
_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


class LoRALinear(nn.Module):
    """y = base(x) + (alpha/r) * (x A^T) B^T, PEFT layout, factors in fp32."""

    def __init__(self, base: nn.Module, a: np.ndarray, b: np.ndarray, scale: float, device):
        super().__init__()
        self.base = base
        self.scale = scale
        self.lora_A = nn.Parameter(torch.from_numpy(a.copy()).to(device))
        self.lora_B = nn.Parameter(torch.from_numpy(b.copy()).to(device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        z = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return y + (self.scale * z).to(y.dtype)


def _features(m: nn.Module) -> tuple[int, int]:
    return int(m.out_features), int(m.in_features)


class TorchSegment(Segment):
    backend = "torch"

    def __init__(self, spec: SegmentSpec, device: str = "cpu", dtype: torch.dtype = torch.float32, grad_scale: float = 1.0):
        self.spec = spec
        self.device = torch.device(device)
        self.dtype = dtype
        self.grad_scale = float(grad_scale)
        self.lora: dict[str, LoRALinear] = {}
        self._sessions: dict[str, tuple[Any, int]] = {}
        self._bad = False
        self.opt: torch.optim.Optimizer | None = None

    # -- subclass hooks --
    def _embed(self, ids: torch.Tensor, offset: int) -> torch.Tensor:
        raise NotImplementedError

    def _body(self, h: torch.Tensor, cache: Any, offset: int) -> torch.Tensor:
        raise NotImplementedError

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _new_cache(self) -> Any:
        raise NotImplementedError

    def _in_device(self) -> torch.device:
        return self.device

    # -- helpers --
    def _wrap(self, parent: nn.Module, attr: str, canonical: str) -> None:
        base = getattr(parent, attr)
        o, i = _features(base)
        a, b = toy.lora_init(canonical, o, i, self.spec.lora_r, self.spec.seed, self.spec.lora_b_std)
        dev = next(base.parameters()).device
        lin = LoRALinear(base, a, b, self.spec.lora_alpha / self.spec.lora_r, dev)
        setattr(parent, attr, lin)
        self.lora[canonical] = lin

    def _params(self) -> list[tuple[str, nn.Parameter]]:
        out = []
        for name in sorted(self.lora):
            out.append((f"{name}.lora_A", self.lora[name].lora_A))
            out.append((f"{name}.lora_B", self.lora[name].lora_B))
        return out

    def _make_opt(self, lr: float = 1e-4, weight_decay: float = 0.0) -> None:
        # foreach=False: plain per-tensor loop, identical arithmetic on every stage
        self.opt = torch.optim.AdamW([p for _, p in self._params()], lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay, foreach=False)

    def _input(self, x: np.ndarray, offset: int = 0, grad: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.spec.is_first:
            return self._embed(torch.from_numpy(np.asarray(x, dtype=np.int64)), offset), None
        h = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(self._in_device(), self.dtype)
        if grad:
            h.requires_grad_(True)
        return h, h

    @staticmethod
    def _loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        lab = labels.reshape(-1).to(logits.device)
        sel = lab != IGNORE
        n = int(sel.sum())
        if n == 0:
            return logits.sum() * 0.0
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1])[sel].float(), lab[sel], reduction="sum") / n

    def _g_in(self, h_in: torch.Tensor | None) -> np.ndarray | None:
        if h_in is None:
            return None
        g = h_in.grad.detach().float() / self.grad_scale
        if not bool(torch.isfinite(g).all()):
            self._bad = True
            g = torch.zeros_like(g)
        return g.cpu().numpy()

    # -- training --
    def forward_train(self, x: np.ndarray) -> tuple[np.ndarray, Any]:
        with torch.enable_grad():
            h, h_in = self._input(x, grad=True)
            out = self._body(h, None, 0)
        return out.detach().float().cpu().numpy(), (h_in, out)

    def backward(self, ctx: Any, g_out: np.ndarray, loss_scale: float = 1.0) -> np.ndarray | None:
        h_in, out = ctx
        g = torch.from_numpy(np.asarray(g_out, dtype=np.float32)).to(out.device)
        out.backward((g * self.grad_scale).to(out.dtype))
        return self._g_in(h_in)

    def loss_backward(self, x: np.ndarray, labels: np.ndarray, loss_scale: float = 1.0) -> tuple[float, np.ndarray | None]:
        with torch.enable_grad():
            h, h_in = self._input(x, grad=True)
            loss = self._loss(self._head(self._body(h, None, 0)), torch.from_numpy(np.asarray(labels, dtype=np.int64)))
            (loss * (loss_scale * self.grad_scale)).backward()
        lv = float(loss.detach())
        if not math.isfinite(lv):
            self._bad = True
        return lv, self._g_in(h_in)

    @torch.no_grad()
    def eval_loss(self, x: np.ndarray, labels: np.ndarray) -> float:
        h, _ = self._input(x)
        return float(self._loss(self._head(self._body(h, None, 0)), torch.from_numpy(np.asarray(labels, dtype=np.int64))))

    def step(self, lr: float | None = None) -> bool:
        ok = not self._bad
        for _, p in self._params():
            if p.grad is not None:
                if self.grad_scale != 1.0:
                    p.grad.div_(self.grad_scale)
                ok = ok and bool(torch.isfinite(p.grad).all())
        if ok:
            if lr is not None:
                for gr in self.opt.param_groups:
                    gr["lr"] = lr
            self.opt.step()
        self.zero_grad()
        return ok

    def zero_grad(self) -> None:
        self.opt.zero_grad(set_to_none=True)
        self._bad = False

    # -- inference --
    @torch.no_grad()
    def infer(self, x: np.ndarray, sid: str | None = None, op: str = "full") -> np.ndarray:
        if op == "full":
            cache, offset = None, 0
        else:
            if op == "start" or sid not in self._sessions:
                self._sessions[sid] = (self._new_cache(), 0)
            cache, offset = self._sessions[sid]
        h, _ = self._input(x, offset=offset)
        out = self._body(h, cache, offset)
        if op != "full":
            self._sessions[sid] = (cache, offset + h.shape[1])
        if self.spec.is_last:
            return self._head(out[:, -1:]).float()[:, -1].cpu().numpy()
        return out.float().cpu().numpy()

    def end_session(self, sid: str) -> None:
        self._sessions.pop(sid, None)

    # -- adapters --
    def lora_state(self) -> dict[str, np.ndarray]:
        return {n: p.detach().float().cpu().numpy().copy() for n, p in self._params()}

    def lora_grads(self) -> dict[str, np.ndarray]:
        return {n: (p.grad.detach().float() / self.grad_scale).cpu().numpy().copy() for n, p in self._params() if p.grad is not None}

    def load_lora_state(self, state: dict[str, np.ndarray]) -> None:
        mine = dict(self._params())
        if set(state) != set(mine):
            missing, extra = sorted(set(mine) - set(state))[:3], sorted(set(state) - set(mine))[:3]
            raise ValueError(f"adapter keys do not match this stage (missing {missing}, unexpected {extra})")
        with torch.no_grad():
            for n, p in mine.items():
                if tuple(state[n].shape) != tuple(p.shape):
                    raise ValueError(f"shape mismatch for {n}: {state[n].shape} vs {tuple(p.shape)}")
                p.copy_(torch.from_numpy(np.asarray(state[n], dtype=np.float32)).to(p.device, p.dtype))


# =========================================================================
# Toy model
# =========================================================================


class _Lin(nn.Module):
    def __init__(self, w: np.ndarray):
        super().__init__()
        self.weight = nn.Parameter(torch.from_numpy(w.copy()), requires_grad=False)
        self.out_features, self.in_features = w.shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


class ToyBlock(nn.Module):
    def __init__(self, cfg: toy.ToyConfig, i: int, w: dict[str, np.ndarray]):
        super().__init__()
        self.cfg = cfg
        p = f"layers.{i}"
        self.norm1 = nn.Parameter(torch.from_numpy(w[f"{p}.norm1.weight"]), requires_grad=False)
        self.norm2 = nn.Parameter(torch.from_numpy(w[f"{p}.norm2.weight"]), requires_grad=False)
        for name in toy.PROJ:
            setattr(self, name, _Lin(w[f"{p}.{name}.weight"]))

    def forward(self, x: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        c = self.cfg
        b, t, d = x.shape
        h = _rms(x, self.norm1)

        def heads(z: torch.Tensor) -> torch.Tensor:
            return z.view(b, t, c.n_heads, c.head_dim).transpose(1, 2)

        q, k, v = heads(self.q_proj(h)), heads(self.k_proj(h)), heads(self.v_proj(h))
        past = 0
        if cache is not None:
            if "k" in cache:
                past = cache["k"].shape[2]
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        att = (q @ k.transpose(-1, -2)) / math.sqrt(c.head_dim)
        qpos = torch.arange(past, past + t, device=x.device)[:, None]
        kpos = torch.arange(past + t, device=x.device)[None, :]
        att = att.masked_fill(kpos > qpos, float("-inf")).softmax(-1)
        o = (att @ v).transpose(1, 2).reshape(b, t, d)
        x = x + self.o_proj(o)
        h = _rms(x, self.norm2)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class ToyTorchSegment(TorchSegment):
    def __init__(self, cfg: toy.ToyConfig, a: int, b: int, lora_r: int = 4, lora_alpha: float = 8.0, lora_b_std: float = 0.0, lr: float = 1e-2, grad_ckpt: bool = False):
        spec = SegmentSpec(a, b, cfg.n_layers, lora_r, lora_alpha, cfg.seed, lora_b_std, toy.PROJ, "toy", cfg.fingerprint(), {"toy": cfg.__dict__})
        spec.validate()
        super().__init__(spec)
        self.cfg = cfg
        self.grad_ckpt = grad_ckpt
        w = toy.stage_weights(cfg, a, b)
        self.blocks = nn.ModuleDict({str(i): ToyBlock(cfg, i, w) for i in range(a, b)})
        if spec.is_first:
            self.tok = torch.from_numpy(w["embed.tok"])
            self.pos = torch.from_numpy(w["embed.pos"])
        if spec.is_last:
            self.norm = torch.from_numpy(w["norm.weight"])
            self.lm_head = torch.from_numpy(w["lm_head.weight"])
        for i in range(a, b):
            for name in toy.PROJ:
                self._wrap(self.blocks[str(i)], name, f"layers.{i}.{name}")
        self._make_opt(lr)

    def _embed(self, ids: torch.Tensor, offset: int) -> torch.Tensor:
        return self.tok[ids] + self.pos[offset : offset + ids.shape[1]]

    def _body(self, h: torch.Tensor, cache: Any, offset: int) -> torch.Tensor:
        for i in range(self.spec.a, self.spec.b):
            blk = self.blocks[str(i)]
            if cache is not None:
                h = blk(h, cache.setdefault(i, {}))
            elif self.grad_ckpt and torch.is_grad_enabled():
                h = checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)
        return h

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(_rms(h, self.norm), self.lm_head)

    def _new_cache(self) -> Any:
        return {}


# =========================================================================
# Hugging Face checkpoints (Qwen3.5/3.8, Qwen2/3, Llama, ...)
# =========================================================================


def build_stage_dir(model_dir: str | Path, a: int, b: int) -> Path:
    """Write ``<model_dir>/.split_lora/stage_A_B`` with a sliced config and renamed tensors.

    Layers ``a..b-1`` become ``layers.0..b-a-1`` of a standalone ``*TextModel``;
    the embedding and lm_head go to their own files. Cached across runs.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoConfig

    model_dir = Path(model_dir)
    out = model_dir / ".split_lora" / f"stage_{a}_{b}"
    if (out / "DONE").exists():
        return out
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    raw_cfg = hf_keys.load_json(model_dir / "config.json")
    n = hf_keys.num_layers(raw_cfg)
    tied = hf_keys.is_tied(raw_cfg)
    text = AutoConfig.from_pretrained(str(model_dir)).get_text_config()
    tc = text.to_dict()
    if getattr(text, "layer_types", None):
        tc["layer_types"] = list(text.layer_types)[a:b]
    tc["num_hidden_layers"] = b - a
    tc["vocab_size"] = 8  # the in-model embedding is unused: we feed inputs_embeds
    tc["pad_token_id"] = None
    tc["tie_word_embeddings"] = False
    tc.pop("mtp_num_hidden_layers", None)
    tc.pop("quantization_config", None)
    tc["model_type"] = text.model_type
    wmap: dict[str, str] = {}
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors in {model_dir}; run `split-lora fetch` first")
    for f in files:
        body, extra = {}, {}
        with safe_open(str(f), framework="pt") as sf:
            for key in sf.keys():
                c = hf_keys.classify(key)
                if c[0] == "layer" and a <= c[1] < b:
                    body[f"layers.{c[1] - a}.{c[2]}"] = sf.get_tensor(key)
                elif c[0] == "norm" and b == n:
                    body[f"norm.{c[1]}"] = sf.get_tensor(key)
                elif c[0] == "embed" and c[1] == "weight" and (a == 0 or (b == n and tied)):
                    extra["embed"] = sf.get_tensor(key)
                elif c[0] == "lm_head" and c[1] == "weight" and b == n:
                    extra["lm_head"] = sf.get_tensor(key)
        if os.environ.get("SPLIT_LORA_DELETE_FETCHED") == "1":
            f.unlink()  # Kaggle: keep peak disk at slice + one shard
        if body:
            part = f"part-{f.stem}.safetensors"
            save_file({k: v.contiguous() for k, v in body.items()}, str(out / part), metadata={"format": "pt"})
            wmap.update({k: part for k in body})
        for kind, t in extra.items():
            save_file({"weight": t.contiguous()}, str(out / f"{kind}.safetensors"), metadata={"format": "pt"})
    if b == n and tied and not (out / "lm_head.safetensors").exists():
        shutil.copy(out / "embed.safetensors", out / "lm_head.safetensors")
    expect = {f"layers.{i - a}." for i in range(a, b)}
    have = {".".join(k.split(".")[:2]) + "." for k in wmap if k.startswith("layers.")}
    if expect - have:
        raise FileNotFoundError(f"{model_dir} is missing tensors for layers {sorted(expect - have)[:4]}...; fetch --layers {a}:{b}")
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))
    (out / "config.json").write_text(json.dumps(tc, indent=1, default=str))
    (out / "DONE").write_text("ok")
    return out


class HFTorchSegment(TorchSegment):
    def __init__(
        self,
        model_dir: str | Path,
        a: int,
        b: int,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        targets: tuple[str, ...] = HF_TARGETS,
        device: str = "auto",
        dtype: str = "auto",
        quant: str = "auto",
        grad_ckpt: bool = True,
        lr: float = 2e-4,
        seed: int = 1234,
        lora_b_std: float = 0.0,
        grad_scale: float | None = None,
    ):
        from safetensors.torch import load_file
        from transformers import AutoModel

        raw_cfg = hf_keys.load_json(Path(model_dir) / "config.json")
        n = hf_keys.num_layers(raw_cfg)
        cuda = torch.cuda.is_available()
        device = ("cuda:0" if cuda else "cpu") if device == "auto" else device
        on_cuda = device.startswith("cuda")
        dtype = ("float16" if on_cuda else "float32") if dtype == "auto" else dtype
        quant = ("nf4" if on_cuda else "none") if quant == "auto" else quant
        tdt = _DTYPES[dtype]
        if grad_scale is None:
            grad_scale = 1024.0 if tdt == torch.float16 else 1.0
        spec = SegmentSpec(a, b, n, lora_r, lora_alpha, seed, lora_b_std, tuple(targets), Path(model_dir).name, hf_keys.config_fingerprint(raw_cfg))
        spec.validate()
        super().__init__(spec, device=device, dtype=tdt, grad_scale=grad_scale)
        sdir = build_stage_dir(model_dir, a, b)
        kw: dict[str, Any] = {"dtype": tdt}
        if quant == "nf4":
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=tdt, bnb_4bit_use_double_quant=True)
        if on_cuda:
            kw["device_map"] = "auto" if torch.cuda.device_count() > 1 and device == "cuda:0" else {"": device}
        self.inner = AutoModel.from_pretrained(str(sdir), **kw)
        if not on_cuda:
            self.inner.to(device)
        self.inner.requires_grad_(False)
        if not spec.is_last:
            self.inner.norm = nn.Identity()
        if grad_ckpt:
            if hasattr(self.inner, "activation_checkpointing_enable"):  # transformers >= 5.27
                self.inner.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            else:
                self.inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        import inspect

        # transformers >= 5.27 renamed past_key_values -> cache
        self._cache_kw = "cache" if "cache" in inspect.signature(self.inner.forward).parameters else "past_key_values"
        self.inner.train()
        self.embed = None
        if spec.is_first:
            w = load_file(str(sdir / "embed.safetensors"))["weight"]
            # embedding lives on CPU when on CUDA (a 248k x 5120 table is 2.5 GB in fp16)
            self.embed = nn.Embedding.from_pretrained(w.to(tdt if on_cuda else torch.float32), freeze=True)
        self.lm_head = None
        if spec.is_last:
            w = load_file(str(sdir / "lm_head.safetensors"))["weight"]
            hdev = self.inner.norm.weight.device if hasattr(self.inner.norm, "weight") else self.device
            self.lm_head = nn.Linear(w.shape[1], w.shape[0], bias=False, device="meta")
            self.lm_head.weight = nn.Parameter(w.to(hdev, tdt), requires_grad=False)
        names = {nm.split(".")[-1] for nm, _ in self.inner.named_modules()}
        self.targets = tuple(t for t in targets if t in names)
        if not self.targets:
            raise ValueError(f"none of the LoRA targets {targets} exist in this model")
        for nm, mod in list(self.inner.named_modules()):
            for child_name, child in list(mod.named_children()):
                if child_name in self.targets and hasattr(child, "in_features") and nm.startswith("layers."):
                    local = int(nm.split(".")[1])
                    canon = f"layers.{local + a}." + ".".join(nm.split(".")[2:] + [child_name])
                    self._wrap(mod, child_name, canon.replace("..", "."))
        self.spec.targets = self.targets
        self._make_opt(lr)
        self.quant = quant

    def _in_device(self) -> torch.device:
        return next(self.inner.layers[0].parameters()).device

    def _embed(self, ids: torch.Tensor, offset: int) -> torch.Tensor:
        return self.embed(ids).to(self._in_device(), self.dtype)

    def _body(self, h: torch.Tensor, cache: Any, offset: int) -> torch.Tensor:
        b, t, _ = h.shape
        pos = torch.arange(offset, offset + t, device=h.device)[None].expand(b, t)
        kw: dict[str, Any] = {}
        lt = getattr(self.inner.config, "layer_types", None)
        if cache is not None and lt and "full_attention" not in lt:
            # transformers' mask helper asks the cache for attention sizes, which a
            # slice made only of linear-attention layers does not have; no mask is needed
            kw["attention_mask"] = {"full_attention": None, "linear_attention": None}
        kw[self._cache_kw] = cache
        out = self.inner(inputs_embeds=h, position_ids=pos, use_cache=cache is not None, **kw)
        return out.last_hidden_state

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        return self.lm_head(h.to(self.lm_head.weight.device))

    def _new_cache(self) -> Any:
        from transformers import DynamicCache

        return DynamicCache(config=self.inner.config)

    @torch.no_grad()
    def infer(self, x: np.ndarray, sid: str | None = None, op: str = "full") -> np.ndarray:
        self.inner.eval()
        try:
            return super().infer(x, sid, op)
        finally:
            self.inner.train()

    def info(self) -> dict[str, Any]:
        d = super().info()
        d.update(quant=self.quant, dtype=str(self.dtype).replace("torch.", ""), targets=list(self.targets), device=str(self.device))
        if torch.cuda.is_available():
            d["cuda_peak_GiB"] = round(sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 2**30, 3)
            d["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        return d
