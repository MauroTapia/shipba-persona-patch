"""Secondary metric: answer forced at the token cap (equal budget for every thinking arm).

For every thinking-on row that did not close ``</think>`` within the cap, append Qwen3's
budget-forcing phrase, ``</think>`` and ``The final answer is $\\boxed{``, then greedy-decode up to 20 more tokens with the
SAME weights as that arm (patch / random re-baked, base clean). Grade with math_verify.
Rows that closed ``</think>`` keep their normal grade. This is a fixed-budget comparison,
not the primary accuracy, and is reported as such.

Usage: python forced_answer.py OUT.json results/eval_baselines.json:base results/full_X.json:patch_...,random_...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from exp_lib import (
    RESULTS,
    Baker,
    dump,
    eos_ids,
    free_mps,
    load,
    prompt_ids,
    score,
    sync,
)
from problems import EVAL

from math_patch import load_patch_artifact

FORCE = (
    "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"
    "The final answer is $\\boxed{"
)
EXTRA = 20


@torch.no_grad()
def forced(model, tok, item: dict, row: dict) -> dict:
    if row["closed_think"]:
        return {"id": row["id"], "forced": False, "pass": row["pass"]}
    p_ids = prompt_ids(tok, item["problem"], thinking=True)
    f_ids = tok(FORCE, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([p_ids + row["ids"] + f_ids], device=model.device)
    eos = eos_ids(tok)
    out = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=EXTRA,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        eos_token_id=eos,
        pad_token_id=tok.pad_token_id,
    )
    sync()
    tail = tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True)
    return {
        "id": row["id"],
        "forced": True,
        "pass": score(row["text"] + FORCE + tail, item["gold"], True),
        "tail": tail,
    }


def main() -> None:
    items = {p["id"]: p for p in EVAL}
    model, tok, _ = load()
    out = {}
    for spec in sys.argv[2:]:
        path, names = spec.split(":")
        rep = json.loads(Path(path).read_text())
        art = (
            load_patch_artifact(RESULTS.parent / rep["direction"])
            if "direction" in rep
            else None
        )
        for name in names.split(","):
            arm = rep["arms"][name]
            baker = None
            if arm["kind"] in ("patch", "random"):
                dirs = {
                    i: art.directions[f"model.layers.{i}.mlp.down_proj"]
                    for i in arm["layers"]
                }
                baker = Baker(model, arm["layers"])
                baker.bake(
                    arm["layers"],
                    dirs,
                    arm["alpha"],
                    arm["kind"],
                    seed=arm.get("seed") or 42,
                )
                assert baker.delta_fro(arm["layers"]) == {
                    int(k): v for k, v in arm["delta_fro"].items()
                }, "re-bake mismatch"
            rows = [forced(model, tok, items[r["id"]], r) for r in arm["rows"]]
            if baker:
                baker.restore()
                baker.assert_clean()
                del baker
            free_mps()
            n_pass = sum(r["pass"] for r in rows)
            out[f"{Path(path).stem}:{name}"] = {
                "passes": n_pass,
                "n": len(rows),
                "rows": rows,
            }
            print(
                f"{name:<26} forced-at-cap pass = {n_pass}/{len(rows)}  "
                + " ".join(f"{r['id']}{'+' if r['pass'] else '-'}" for r in rows),
                flush=True,
            )
    dump(Path(sys.argv[1]), {"phrase": FORCE, "extra_tokens": EXTRA, "arms": out})


if __name__ == "__main__":
    main()
