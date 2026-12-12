"""Mechanistic check on the one natural loop we observed (base, e09), never used for calibration.

Teacher-forces the base e09 trace and reports the mean projection h . v (residual at the
output of blocks 15..18) on the pre-loop span vs the loop span, with clean weights and with
the patch baked (v_rep, L15-18, alpha 1.5 and 2.0), plus a norm-matched random control.
This is what the gdb meter would show on that trace.

Usage: python probe.py
"""

from __future__ import annotations

import json

import torch
from exp_lib import RESULTS, Baker, dump, free_mps, load, prompt_ids, residuals
from problems import EVAL

from math_patch import load_patch_artifact

LAYERS = [15, 16, 17, 18]


def main() -> None:
    base = json.loads((RESULTS / "eval_baselines.json").read_text())["arms"]["base"]
    row = next(r for r in base["rows"] if r["id"] == "e09")
    assert row["loop"], "e09 base is expected to loop"
    item = next(p for p in EVAL if p["id"] == "e09")
    art = load_patch_artifact(RESULTS / "direction_v.pt")
    dirs = {i: art.directions[f"model.layers.{i}.mlp.down_proj"] for i in LAYERS}
    model, tok, _ = load()
    p_ids = prompt_ids(tok, item["problem"], thinking=True)
    ids = torch.tensor([p_ids + row["ids"]])
    s, ls = len(p_ids), len(p_ids) + row["loop_start"]
    baker = Baker(model, LAYERS)
    out = {
        "id": "e09",
        "loop_start": row["loop_start"],
        "tokens": row["tokens"],
        "conditions": {},
    }
    for name, kind, alpha in (
        ("clean", None, 0),
        ("patch_a1.5", "patch", 1.5),
        ("patch_a2.0", "patch", 2.0),
        ("random_a2.0", "random", 2.0),
    ):
        baker.restore()
        if kind:
            baker.bake(LAYERS, dirs, alpha, kind, seed=42)
        res = residuals(model, ids, LAYERS)
        out["conditions"][name] = {
            i: {
                "pre_loop": round(float((res[i][s:ls] @ dirs[i]).mean()), 3),
                "loop": round(float((res[i][ls:] @ dirs[i]).mean()), 3),
            }
            for i in LAYERS
        }
        print(name, out["conditions"][name], flush=True)
        free_mps()
    baker.restore()
    baker.assert_clean()
    dump(RESULTS / "probe_e09.json", out)


if __name__ == "__main__":
    main()
