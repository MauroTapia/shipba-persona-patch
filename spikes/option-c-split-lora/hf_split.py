"""Split a Hugging Face Llama/Qwen2-style causal LM at decoder layer K.

Generic over models that expose ``model.model.embed_tokens``,
``model.model.layers``, ``model.model.norm``, ``model.model.rotary_emb`` and
``model.lm_head`` (Llama, Qwen2/2.5, Mistral, and most of their clones).

Two ways in:

* ``split_model(model, k)``: wrap an already-loaded model by reference.
  Used by the tests on a tiny random-init config (no downloads).
* ``load_stage(path_or_id, stage, k, ...)``: build the skeleton on the
  ``meta`` device and materialize **only** this stage's tensors from the
  safetensors shards. A 16 GB machine never holds the other half. Tested on
  a tiny random model saved with ``save_pretrained``; not yet run on a real
  7B/14B checkpoint (that is Sunday's first hour).

Choices that keep this independent of the transformers version:

* the causal mask is an explicit additive 4D float mask ``(B, 1, T, T)``,
  which ``create_causal_mask`` passes through and both eager and SDPA
  attention accept;
* each stage owns a fresh rotary embedding (no parameters, cheap);
* decoder-layer outputs are unwrapped whether they are a tensor or a tuple.

LoRA: every ``nn.Linear`` named in ``TARGETS`` inside the stage's layers is
wrapped by ``model_parts.LoRALinear``. The init seed is a function of
``(seed, global_layer, module_name)``, so both machines and the single-node
reference start from identical adapters.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from model_parts import LoRALinear

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def _lora_seed(seed: int, layer: int, name: str) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed * 1_000_003 + layer * 101 + TARGETS.index(name))
    return g


def inject_lora(layers: nn.ModuleDict, r: int, alpha: float, seed: int, b_std: float = 0.0, targets=TARGETS) -> None:
    """Replace target nn.Linear modules inside each decoder layer, in place."""
    for gidx, layer in layers.items():
        for parent_name, parent in list(layer.named_modules()):
            for child_name, child in list(parent.named_children()):
                if child_name in targets and isinstance(child, nn.Linear):
                    g = _lora_seed(seed, int(gidx), child_name)
                    setattr(parent, child_name, LoRALinear.wrap(child, r, alpha, g, b_std))
    for name, p in layers.named_parameters():
        p.requires_grad_(name.endswith("lora_A") or name.endswith("lora_B"))


def causal_mask(b: int, t: int, dtype: torch.dtype, device) -> torch.Tensor:
    m = torch.full((t, t), torch.finfo(dtype).min, dtype=dtype, device=device).triu(1)
    return m.view(1, 1, t, t).expand(b, 1, t, t)


def _run_layers(layers: nn.ModuleDict, h: torch.Tensor, rotary: nn.Module, grad_ckpt: bool) -> torch.Tensor:
    b, t, _ = h.shape
    pos = torch.arange(t, device=h.device).unsqueeze(0).expand(b, t)
    pe = rotary(h, pos)
    mask = causal_mask(b, t, h.dtype, h.device)

    def call(layer, x):
        out = layer(x, attention_mask=mask, position_ids=pos, position_embeddings=pe)
        return out[0] if isinstance(out, tuple) else out

    for layer in layers.values():
        if grad_ckpt and torch.is_grad_enabled():
            h = checkpoint(call, layer, h, use_reentrant=False)
        else:
            h = call(layer, h)
    return h


class HFStage0(nn.Module):
    def __init__(self, embed: nn.Module, layers: nn.ModuleDict, rotary: nn.Module, grad_ckpt: bool = False):
        super().__init__()
        self.embed_tokens, self.layers, self.rotary_emb, self.grad_ckpt = embed, layers, rotary, grad_ckpt
        for p in self.embed_tokens.parameters():
            p.requires_grad_(False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return _run_layers(self.layers, self.embed_tokens(ids), self.rotary_emb, self.grad_ckpt)


class HFStage1(nn.Module):
    def __init__(self, layers: nn.ModuleDict, norm: nn.Module, lm_head: nn.Module, rotary: nn.Module, grad_ckpt: bool = False):
        super().__init__()
        self.layers, self.norm, self.lm_head, self.rotary_emb, self.grad_ckpt = layers, norm, lm_head, rotary, grad_ckpt
        for p in list(self.norm.parameters()) + list(self.lm_head.parameters()):
            p.requires_grad_(False)

    def forward(self, h: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = _run_layers(self.layers, h, self.rotary_emb, self.grad_ckpt)
        logits = self.lm_head(self.norm(h)).float()
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))


def split_model(
    model: nn.Module, k: int, lora_r: int = 8, lora_alpha: float = 16.0, seed: int = 1234, b_std: float = 0.0, grad_ckpt: bool = False
) -> tuple[HFStage0, HFStage1]:
    """Wrap a loaded *ForCausalLM by reference and inject LoRA. Mutates ``model``."""
    base = model.model
    n = len(base.layers)
    if not 0 < k < n:
        raise ValueError(f"K must be in [1, {n - 1}]")
    l0 = nn.ModuleDict({str(i): base.layers[i] for i in range(k)})
    l1 = nn.ModuleDict({str(i): base.layers[i] for i in range(k, n)})
    for p in model.parameters():
        p.requires_grad_(False)
    inject_lora(l0, lora_r, lora_alpha, seed, b_std)
    inject_lora(l1, lora_r, lora_alpha, seed, b_std)
    return HFStage0(base.embed_tokens, l0, base.rotary_emb, grad_ckpt), HFStage1(l1, base.norm, model.lm_head, base.rotary_emb, grad_ckpt)


# --------------------------------------------------------------------------
# Per-stage loading: only this stage's tensors ever hit RAM.
# --------------------------------------------------------------------------


def _resolve(path_or_id: str, needed_prefixes: tuple[str, ...] | None = None) -> Path:
    p = Path(path_or_id)
    if p.is_dir():
        return p
    from huggingface_hub import hf_hub_download, snapshot_download

    try:
        idx = hf_hub_download(path_or_id, "model.safetensors.index.json")
        wmap = json.loads(Path(idx).read_text())["weight_map"]
        files = sorted({f for key, f in wmap.items() if needed_prefixes is None or key.startswith(needed_prefixes)})
    except Exception:  # single-file checkpoint
        files = ["model.safetensors"]
    return Path(snapshot_download(path_or_id, allow_patterns=["*.json", "tokenizer*", *files]))


def _stage_keys(k: int, n: int, stage: int, tied: bool) -> tuple[str, ...]:
    if stage == 0:
        return ("model.embed_tokens.",) + tuple(f"model.layers.{i}." for i in range(k))
    head = ("model.embed_tokens.",) if tied else ("lm_head.",)
    return tuple(f"model.layers.{i}." for i in range(k, n)) + ("model.norm.",) + head


def _read_tensors(root: Path, prefixes: tuple[str, ...]) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    out: dict[str, torch.Tensor] = {}
    for f in sorted(root.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as sf:
            for key in sf.keys():
                if key.startswith(prefixes):
                    out[key] = sf.get_tensor(key)
    return out


def load_stage(
    path_or_id: str,
    stage: int,
    k: int | None,
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    device: str = "cpu",
    dtype: str = "bfloat16",
    seed: int = 1234,
    grad_ckpt: bool = False,
    b_std: float = 0.0,
):
    """Materialize Stage 0 or Stage 1 of a checkpoint without loading the other half.

    Returns ``(module, fingerprint, info)``.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    if stage not in (0, 1):
        raise ValueError("stage must be 0 or 1 (a 3-way relay is pipeline.MiddleStage)")
    root = Path(path_or_id) if Path(path_or_id).is_dir() else None
    cfg = AutoConfig.from_pretrained(str(root or path_or_id))
    n = cfg.num_hidden_layers
    k = k or n // 2
    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    prefixes = _stage_keys(k, n, stage, tied)
    root = root or _resolve(path_or_id, prefixes)
    tdt = _DTYPES[dtype]

    with torch.device("meta"):
        try:
            skel = AutoModelForCausalLM.from_config(cfg, dtype=tdt)
        except TypeError:  # transformers < 4.56 spells it torch_dtype
            skel = AutoModelForCausalLM.from_config(cfg, torch_dtype=tdt)
    base = skel.model
    try:
        rotary = type(base.rotary_emb)(config=cfg, device=device)
    except TypeError:  # newer transformers: no device kwarg
        rotary = type(base.rotary_emb)(config=cfg).to(device)
    tensors = _read_tensors(root, prefixes)

    def take(module: nn.Module, prefix: str) -> nn.Module:
        sd = {kk[len(prefix) :]: v.to(device, tdt) for kk, v in tensors.items() if kk.startswith(prefix)}
        module.load_state_dict(sd, strict=True, assign=True)
        return module

    if stage == 0:
        layers = nn.ModuleDict({str(i): take(base.layers[i], f"model.layers.{i}.") for i in range(k)})
        embed = take(base.embed_tokens, "model.embed_tokens.")
        for p in list(embed.parameters()) + list(layers.parameters()):
            p.requires_grad_(False)
        inject_lora(layers, lora_r, lora_alpha, seed, b_std)
        module: nn.Module = HFStage0(embed, layers, rotary, grad_ckpt)
    else:
        layers = nn.ModuleDict({str(i): take(base.layers[i], f"model.layers.{i}.") for i in range(k, n)})
        norm = take(base.norm, "model.norm.")
        head = skel.lm_head
        hk = "model.embed_tokens.weight" if tied else "lm_head.weight"
        head.load_state_dict({"weight": tensors[hk].to(device, tdt)}, strict=True, assign=True)
        for p in list(layers.parameters()) + list(norm.parameters()) + list(head.parameters()):
            p.requires_grad_(False)
        inject_lora(layers, lora_r, lora_alpha, seed, b_std)
        module = HFStage1(layers, norm, head, rotary, grad_ckpt)
    del skel
    fp = hashlib.sha256(json.dumps([str(path_or_id).rstrip("/").split("/")[-1], n, k, lora_r, lora_alpha, seed]).encode()).hexdigest()[:16]
    info = {"backend": "hf", "model": os.path.basename(str(path_or_id).rstrip("/")), "split_k": k, "n_layers": n, "stage": stage}
    return module.to(device), fp, info


def text_batches(path_or_id: str, text_file: str | None, batch: int, seq: int):
    """Deterministic sliding windows over a text file (or a built-in paragraph).

    If the checkpoint has no tokenizer (tiny test models), falls back to a
    fixed pseudo-random token stream over the config's vocab and says so.
    """
    from transformers import AutoConfig, AutoTokenizer

    text = Path(text_file).read_text() if text_file else ("Split learning sends activations forward and gradients back across a cut. " * 200)
    try:
        tok = AutoTokenizer.from_pretrained(path_or_id)
        ids = torch.tensor(tok(text)["input_ids"], dtype=torch.long)
    except (OSError, ValueError, TypeError):
        ids = torch.zeros(0, dtype=torch.long)
    if len(ids) < seq + 2 and text_file is None:
        vocab = AutoConfig.from_pretrained(path_or_id).vocab_size
        g = torch.Generator().manual_seed(0)
        motif = torch.randint(0, vocab, (37,), generator=g)
        ids = motif.repeat(200)  # learnable: period-37 sequence
        print(json.dumps({"warning": "no tokenizer; using synthetic period-37 token stream"}), flush=True)
    if len(ids) < seq + 2:
        raise ValueError("text too short for --seq")

    def get(i: int):
        starts = [((i * batch + j) * seq) % (len(ids) - seq - 1) for j in range(batch)]
        x = torch.stack([ids[s : s + seq] for s in starts])
        y = torch.stack([ids[s + 1 : s + seq + 1] for s in starts])
        return x, y

    return get
