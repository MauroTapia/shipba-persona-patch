"""Stage-0 loops shared by ``split-lora train`` / ``generate`` and ``split-lora pull``.

Pure orchestration over ``ChainHead``; the math lives in the segments. ``emit``
receives the same dicts ``split-lora train`` has always printed as JSON lines.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable

from . import toy

Emit = Callable[[dict], None]


def log_json(obj: dict) -> None:
    print(json.dumps(obj, default=str), flush=True)


def make_batches(seg, toy_mode: bool, model: str | None, data: str | None, eval_data: str | None, batch: int, seq: int, max_len: int, seed: int = 0):
    """Return ``(batch_fn(i) -> (ids, labels), held_out_batches)`` for stage 0."""
    if toy_mode:
        cfg = seg.cfg

        def batch_fn(i: int):
            return toy.make_batch(cfg, batch, seq, i)

        held = [toy.make_batch(cfg, batch, seq, 10_000 + i) for i in range(2)]
        return batch_fn, held
    if not data:
        raise SystemExit("--data file.jsonl is required with --model (lines: {'prompt','completion'} or {'text'})")
    from .data import JsonlBatches

    tk = load_stage_tokenizer(seg, model)
    batch_fn = JsonlBatches(tk, data, batch, max_len, seed=seed)
    held = []
    if eval_data:
        ev = JsonlBatches(tk, eval_data, 1, max_len, seed=0)
        held = [ev(i) for i in range(len(ev))]
    return batch_fn, held


def load_stage_tokenizer(seg, model: str):
    from .data import load_tokenizer
    from .stages import resolve_model

    return load_tokenizer(str(resolve_model(model, seg.spec.a, seg.spec.b, quiet=True)))


def base_lr_of(seg) -> float:
    return seg.opt.param_groups[0]["lr"] if getattr(seg, "opt", None) is not None else seg.lr


def train_loop(head, batch_fn, held: list, steps: int, grad_accum: int = 1, base_lr: float = 1e-2, schedule: str = "constant", warmup: int = 0, eval_every: int = 0,
               emit: Emit = log_json, on_step: Callable[[int, list, float], None] | None = None, should_stop: Callable[[], bool] | None = None) -> dict:
    """The stage-0 training loop. Returns a summary with per-micro-step losses and held-out loss before/after.

    ``on_step(step, micro_stats, lr)`` gets the full stats of each optimizer step (with ``hops``);
    ``should_stop()`` is checked after each step, so a stop never leaves a stage mid-accumulation.
    """
    from .stages import cosine_lr

    out: dict = {"losses": [], "eval_before": None, "eval_after": None, "done_steps": 0}

    def ev() -> float:
        return sum(head.eval_loss(x, y) for x, y in held) / len(held)

    if held:
        out["eval_before"] = ev()
        emit({"eval": "before", "loss": out["eval_before"]})
    t_start = time.time()
    for s in range(steps):
        lr = cosine_lr(base_lr, s, steps, warmup) if schedule == "cosine" else base_lr
        micros = []
        for m in range(grad_accum):
            ids, labels = batch_fn(s * grad_accum + m)
            st = head.train_micro(ids, labels, step=(m == grad_accum - 1), loss_scale=1.0 / grad_accum, lr=lr)
            micros.append(st)
            out["losses"].append(st["loss"])
            emit({"step": s, "micro": m, "lr": lr, **{k: v for k, v in st.items() if k != "hops"}, "hops_ms": [h.get("server_ms") for h in st["hops"]]})
        out["done_steps"] = s + 1
        if on_step:
            on_step(s, micros, lr)
        if held and eval_every and (s + 1) % eval_every == 0:
            emit({"eval": s + 1, "loss": ev()})
        if should_stop and should_stop():
            break
    out["seconds"] = round(time.time() - t_start, 1)
    emit({"done_steps": out["done_steps"], "opt_steps_stage0": head.opt_steps, "skipped_stage0": head.skipped, "seconds": out["seconds"]})
    if held:
        out["eval_after"] = ev()
        emit({"eval": "after", "loss": out["eval_after"]})
    return out


def toy_prompt_ids(prompt: str, vocab: int) -> list[int]:
    """Toy prompts are space-separated ids; any other text maps each character to ``ord(c) % vocab``."""
    try:
        return [int(x) % vocab for x in prompt.split()]
    except ValueError:
        return [ord(c) % vocab for c in prompt]


def newline_token_ids(tk) -> tuple[int, ...]:
    """Every token whose text has a line break (byte-level BPE writes it as ``Ċ``): a one-line answer ends at any of them."""
    return tuple(i for t, i in tk.get_vocab().items() if "Ċ" in t or "\n" in t)


def generate(head, seg, toy_mode: bool, model: str | None, prompt: str, max_new_tokens: int, use_cache: bool = True, strict_toy_ids: bool = True,
             one_line: bool = False) -> dict:
    """Greedy split generation from stage 0. Returns ids (toy) or text (real model) plus timing.

    ``one_line`` stops at the first line break instead of spending a chain round trip per token up to ``max_new_tokens``.
    """
    if toy_mode:
        t0 = time.time()
        ids = [int(x) for x in prompt.split()] if strict_toy_ids else toy_prompt_ids(prompt, seg.cfg.vocab_size)
        out = head.generate(ids, max_new_tokens, use_cache=use_cache)
        return {"prompt_ids": ids, "new_ids": out, "seconds": round(time.time() - t0, 2)}
    tk = load_stage_tokenizer(seg, model)
    t0 = time.time()
    eos = tuple(x for x in [tk.eos_token_id] if x is not None) + (newline_token_ids(tk) if one_line else ())
    out = head.generate(tk(prompt)["input_ids"], max_new_tokens, eos, use_cache=use_cache)
    dt = time.time() - t0
    return {"text": tk.decode(out, skip_special_tokens=True), "new_tokens": len(out), "seconds": round(dt, 2), "ms_per_token": round(1e3 * dt / max(1, len(out)), 1)}
