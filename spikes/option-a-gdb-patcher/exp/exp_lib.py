"""Shared helpers for exp-01 (Qwen3-1.7B, bf16, Apple MPS, batch size 1, greedy).

Scoring is the ``math_verify`` package against the gold, on the text after
``</think>`` when thinking is on. A trace that never closes its think block has
no final answer and fails. No LLM judge.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

EXP_DIR = Path(__file__).resolve().parent
RESULTS = EXP_DIR / "results"
SPIKE_DIR = EXP_DIR.parent
if str(SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(SPIKE_DIR))

from math_patch import bake_linear_

MODEL_ID = "Qwen/Qwen3-1.7B"
DTYPE = torch.bfloat16
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
# Loop = some 20-token span (token ids, verbatim) occurs >= 3 times in the completion.
LOOP_N = 20
LOOP_MIN_COUNT = 3


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load(dtype: torch.dtype = DTYPE):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
    model.to(device())
    model.eval()
    sync()
    return model, tok, time.perf_counter() - t0


def sync() -> None:
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def free_mps() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def render(tok, problem: str, thinking: bool) -> str:
    messages = [{"role": "user", "content": problem + SUFFIX}]
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )


def prompt_ids(tok, problem: str, thinking: bool) -> list[int]:
    return tok(render(tok, problem, thinking), return_tensors="pt")["input_ids"][
        0
    ].tolist()


def eos_ids(tok) -> list[int]:
    ids = {
        tok.convert_tokens_to_ids("<|im_end|>"),
        tok.convert_tokens_to_ids("<|endoftext|>"),
    }
    return sorted(i for i in ids if i is not None)


@torch.no_grad()
def generate_one(model, tok, prompt: str, max_new_tokens: int) -> dict:
    """Greedy, batch size 1. Returns completion ids (incl. EOS), seconds, tok/s."""
    eos = eos_ids(tok)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    sync()
    t0 = time.perf_counter()
    gen = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        eos_token_id=eos,
        pad_token_id=tok.pad_token_id,
    )
    sync()
    dt = time.perf_counter() - t0
    ids = gen[0, enc["input_ids"].shape[1] :].tolist()
    del enc, gen
    return {
        "ids": ids,
        "eos": bool(ids) and ids[-1] in eos,
        "seconds": round(dt, 3),
        "tok_s": round(len(ids) / dt, 2) if dt > 0 else None,
    }


def loop_info(ids: list[int], n: int = LOOP_N, min_count: int = LOOP_MIN_COUNT) -> dict:
    """Verbatim-repetition loop detector on token ids.

    ``loop`` is True if some ``n``-gram occurs ``>= min_count`` times. ``loop_start``
    is the first position of the earliest n-gram reaching that count. ``rep_rate`` is
    1 - distinct n-grams / total n-grams (0 = no repeated n-gram at all).
    """
    if len(ids) < n:
        return {"loop": False, "loop_start": None, "max_rep": 0, "rep_rate": 0.0}
    counts: Counter = Counter()
    first: dict = {}
    loop_start = None
    total = len(ids) - n + 1
    for i in range(total):
        key = tuple(ids[i : i + n])
        counts[key] += 1
        first.setdefault(key, i)
        if loop_start is None and counts[key] >= min_count:
            loop_start = first[key]
    return {
        "loop": loop_start is not None,
        "loop_start": loop_start,
        "max_rep": max(counts.values()),
        "rep_rate": round(1 - len(counts) / total, 4),
    }


def final_answer_text(text: str, thinking: bool) -> str | None:
    """Text the grader sees.

    Thinking off: the whole completion. Thinking on: the think block must be closed
    (the model committed); grade the text after ``</think>``, or, if that summary was
    cut by the token cap before any ``\\boxed``, the whole completion (math_verify then
    takes the boxed answer written right before ``</think>``).
    """
    if not thinking:
        return text.split("</think>")[-1]
    if "</think>" not in text:
        return None
    after = text.split("</think>", 1)[1]
    return after if "\\boxed" in after else text


def score(text: str, gold: str, thinking: bool) -> bool:
    from math_verify import parse, verify

    answer = final_answer_text(text, thinking)
    if answer is None or not answer.strip():
        return False
    try:
        g = parse("$" + gold + "$") or parse(gold)
        return bool(verify(g, parse(answer)))
    except Exception:  # noqa: BLE001 - any math_verify parse error is a FAIL
        return False


def row_for(tok, gen: dict, item: dict, thinking: bool, cap: int) -> dict:
    text = tok.decode(gen["ids"], skip_special_tokens=False)
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    li = loop_info(gen["ids"])
    return {
        "id": item["id"],
        "gold": item["gold"],
        "tokens": len(gen["ids"]),
        "eos": gen["eos"],
        "cap_hit": (not gen["eos"]) and len(gen["ids"]) >= cap,
        "closed_think": (not thinking) or ("</think>" in text),
        **li,
        "pass": score(text, item["gold"], thinking),
        "seconds": gen["seconds"],
        "tok_s": gen["tok_s"],
        "text": text,
        "ids": gen["ids"],
    }


def aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {}
    tokens = sum(r["tokens"] for r in rows)
    seconds = sum(r["seconds"] for r in rows)
    return {
        "n": n,
        "passes": sum(r["pass"] for r in rows),
        "acc": sum(r["pass"] for r in rows) / n,
        "avg_tokens": tokens / n,
        "loops": sum(r["loop"] for r in rows),
        "loop_rate": sum(r["loop"] for r in rows) / n,
        "cap_hits": sum(r["cap_hit"] for r in rows),
        "closed_think": sum(r["closed_think"] for r in rows),
        "avg_rep_rate": sum(r["rep_rate"] for r in rows) / n,
        "seconds": round(seconds, 1),
        "tok_s": round(tokens / seconds, 2) if seconds else None,
    }


class Baker:
    """Bake a patch or a norm-matched random control into down_proj, then restore.

    Keeps a copy of only the down_proj weights of ``layers``.
    """

    def __init__(self, model, layers: list[int]):
        self.mods = {i: model.model.layers[i].mlp.down_proj for i in layers}
        self.backup = {i: m.weight.detach().clone() for i, m in self.mods.items()}

    def bake(
        self,
        layers: list[int],
        directions: dict[int, torch.Tensor],
        alpha: float,
        kind: str,
        seed: int,
    ):
        self.restore()
        for i in layers:
            v = directions[i].to(device=self.mods[i].weight.device, dtype=torch.float32)
            bake_linear_(
                self.mods[i], v, alpha=alpha, side="left", kind=kind, seed=seed + i
            )

    def delta_fro(self, layers: list[int]) -> dict[int, float]:
        return {
            i: round(
                float(
                    torch.linalg.matrix_norm(
                        self.mods[i].weight.float() - self.backup[i].float(), ord="fro"
                    )
                ),
                4,
            )
            for i in layers
        }

    def restore(self):
        with torch.no_grad():
            for i, m in self.mods.items():
                m.weight.copy_(self.backup[i])

    def assert_clean(self):
        for i, m in self.mods.items():
            assert torch.equal(m.weight, self.backup[i]), f"layer {i} not restored"


@torch.no_grad()
def residuals(
    model, input_ids: torch.Tensor, layers: list[int]
) -> dict[int, torch.Tensor]:
    """Residual stream at the output of block i (hidden_states[i+1]), every position, fp32 cpu."""
    out = model(
        input_ids=input_ids.to(model.device), output_hidden_states=True, use_cache=False
    )
    res = {i: out.hidden_states[i + 1][0].float().cpu() for i in layers}
    del out
    return res


def dump(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.replace(path)
