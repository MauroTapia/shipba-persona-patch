"""Estimate the loop direction v on Qwen3-1.7B from the model's own greedy traces.

Step 1 (``--gen``): greedy thinking-on traces for the 24 CALIB problems
(batch size 1, cap ``--cap``), saved to results/calib_traces.json.

Step 2 (``--extract``): position-matched contrastive pairs, one per non-looping trace.

  prefix  = prompt + first P completion tokens of the trace (P = clamp(L/2, 96, 320))
  seg     = the last SEG tokens of that prefix
  pos     = prefix + seg repeated REPS times   (a loop built from the model's own text)
  neg     = prefix + the real next SEG*REPS tokens of the same trace (the trace moving on)

Each side is averaged over the same absolute positions [P+SEG, P+SEG*REPS) (copies 2..REPS,
i.e. after the model has already seen the span once), and only where the real trace
exists. v_layer = normalize(mean_pairs(pos) - mean_pairs(neg)), residual at the output of
block i. Traces that loop naturally are not used to build v; they are a held-out check:
projection on their loop region vs their pre-loop region.

Usage: python calibrate.py --gen --extract
"""

from __future__ import annotations

import argparse
import json
import random
import re

import torch
from exp_lib import (
    MODEL_ID,
    RESULTS,
    dump,
    free_mps,
    generate_one,
    load,
    prompt_ids,
    render,
    residuals,
    row_for,
)
from problems import CALIB

from math_patch import compute_direction, load_patch_artifact, save_patch_artifact

LAYERS = list(range(8, 26))
SEG = 48
REPS = 4


def fit(pos_means: list[dict], neg_means: list[dict]) -> tuple[dict, dict]:
    """Per layer: v = normalize(mean(pos) - mean(neg)) and split-half held-out pair accuracy."""
    idx = list(range(len(pos_means)))
    random.Random(0).shuffle(idx)
    halves = (idx[::2], idx[1::2])
    directions, stats = {}, {}
    for i in LAYERS:
        P_ = torch.stack([m[i] for m in pos_means])
        N_ = torch.stack([m[i] for m in neg_means])
        v = compute_direction(P_, N_)
        heldout = []
        for tr, te in (halves, halves[::-1]):
            vh = compute_direction(P_[tr], N_[tr])
            heldout += [float((P_[k] - N_[k]) @ vh) > 0 for k in te]
        gap = P_ @ v - N_ @ v
        stats[i] = {
            "pair_gap_mean": round(float(gap.mean()), 3),
            "pair_gap_std": round(float(gap.std()), 3),
            "heldout_pair_acc": round(sum(heldout) / len(heldout), 3),
            "resid_norm_neg": round(float(N_.norm(dim=1).mean()), 2),
        }
        directions[i] = v
    return directions, stats


def gen(model, tok, cap: int) -> list[dict]:
    rows = []
    for item in CALIB:
        g = generate_one(model, tok, render(tok, item["problem"], thinking=True), cap)
        r = row_for(tok, g, item, True, cap)
        rows.append(r)
        print(
            f"{item['id']}  tok={r['tokens']:4d}  pass={r['pass']!s:5}  loop={r['loop']!s:5}"
            f"  closed={r['closed_think']!s:5}  {r['tok_s']} tok/s",
            flush=True,
        )
        free_mps()
    dump(RESULTS / "calib_traces.json", {"model": MODEL_ID, "cap": cap, "rows": rows})
    return rows


def extract(model, tok, rows: list[dict]) -> None:
    probs = {p["id"]: p for p in CALIB}
    pos_means, neg_means, used = [], [], []
    for r in rows:
        if r["loop"]:
            continue
        ids = r["ids"]
        L = len(ids)
        P = max(96, min(320, L // 2))
        span = SEG * REPS
        avail = min(span, L - P)  # real continuation available for the negative
        if avail < SEG * 2:
            print(f"skip {r['id']}: L={L} too short for a pair")
            continue
        p_ids = prompt_ids(tok, probs[r["id"]]["problem"], thinking=True)
        prefix = p_ids + ids[:P]
        seg = ids[P - SEG : P]
        pos_seq = prefix + seg * REPS
        neg_seq = prefix + ids[P : P + avail]
        a, b = len(prefix) + SEG, len(prefix) + avail
        rp = residuals(model, torch.tensor([pos_seq]), LAYERS)
        rn = residuals(model, torch.tensor([neg_seq]), LAYERS)
        pos_means.append({i: rp[i][a:b].mean(0) for i in LAYERS})
        neg_means.append({i: rn[i][a:b].mean(0) for i in LAYERS})
        used.append({"id": r["id"], "L": L, "P": P, "positions": b - a})
        free_mps()
    n = len(used)
    print(f"pairs: {n}")
    if n < 8:
        raise SystemExit("not enough pairs")

    directions, stats = fit(pos_means, neg_means)
    for i in LAYERS:
        print(f"layer {i:2d}  {stats[i]}", flush=True)
    names = LAYERS
    M = torch.stack([directions[i] for i in names])
    cos = M @ M.T
    print(
        "cos(v_i, v_i+1):",
        [round(float(cos[k, k + 1]), 3) for k in range(len(names) - 1)],
    )

    # Held-out check on natural loops (never used to build v).
    natural = []
    for r in rows:
        if not r["loop"] or not r["loop_start"] or r["loop_start"] < 32:
            continue
        p_ids = prompt_ids(tok, probs[r["id"]]["problem"], thinking=True)
        res = residuals(model, torch.tensor([p_ids + r["ids"]]), LAYERS)
        s, ls = len(p_ids), len(p_ids) + r["loop_start"]
        natural.append(
            {
                "id": r["id"],
                "loop_start": r["loop_start"],
                "proj_pre_loop": {
                    i: round(float(res[i][s:ls].mean(0) @ directions[i]), 3)
                    for i in LAYERS
                },
                "proj_loop": {
                    i: round(float(res[i][ls:].mean(0) @ directions[i]), 3)
                    for i in LAYERS
                },
            }
        )
        free_mps()
    for nl in natural:
        print(
            f"natural loop {nl['id']}: proj loop-minus-pre at L15..18 =",
            [
                round(nl["proj_loop"][i] - nl["proj_pre_loop"][i], 2)
                for i in (15, 16, 17, 18)
            ],
        )

    save_patch_artifact(
        RESULTS / "direction_v.pt",
        {f"model.layers.{i}.mlp.down_proj": directions[i] for i in LAYERS},
        alpha=2.0,
        metadata={
            "model": MODEL_ID,
            "side": "left",
            "space": "residual stream at block output (hidden_states[i+1])",
            "method": "position-matched pairs: own-trace prefix + repeated 48-token span vs real continuation",
            "seg": SEG,
            "reps": REPS,
            "pairs": n,
        },
    )
    dump(
        RESULTS / "calibration.json",
        {
            "model": MODEL_ID,
            "layers": LAYERS,
            "seg": SEG,
            "reps": REPS,
            "pairs": used,
            "layer_stats": stats,
            "cos_adjacent": [
                round(float(cos[k, k + 1]), 4) for k in range(len(names) - 1)
            ],
            "cos_matrix": [[round(float(x), 3) for x in row] for row in cos],
            "natural_loop_check": natural,
            "n_calib_traces": len(rows),
            "n_natural_loops": sum(r["loop"] for r in rows),
        },
    )
    print("saved results/direction_v.pt and results/calibration.json")


def gold_patterns(gold: str) -> list[str]:
    m = re.fullmatch(r"\\frac\{(\d+)\}\{(\d+)\}", gold)
    if m:
        a, b = m.groups()
        return [rf"(?<!\d){a}/{b}(?!\d)", rf"frac\{{{a}\}}\{{{b}\}}"]
    return [rf"(?<![\d.]){re.escape(gold)}(?![\d])"]


def extract_ot(model, tok, rows: list[dict]) -> None:
    """Overthinking direction v_ot from the same 24 traces.

    For each trace, t* = first completion token at which the gold value appears in the
    think text. neg = positions [0, t*) (solving), pos = positions [t*+32, end of think)
    (re-checking an answer already found). v_ot = normalize(mean(pos) - mean(neg)).
    Caveat: pos is always later in the trace than neg (position confound).
    """
    probs = {p["id"]: p for p in CALIB}
    pos_means, neg_means, used = [], [], []
    for r in rows:
        ids, text = r["ids"], r["text"]
        think_end = text.find("</think>")
        think = text if think_end < 0 else text[:think_end]
        hits = [
            m.start()
            for pat in gold_patterns(r["gold"])
            for m in re.finditer(pat, think)
        ]
        if not hits:
            print(f"skip {r['id']}: gold never written in think")
            continue
        char = min(hits)
        lo, hi = 1, len(ids)
        while lo < hi:  # smallest k with len(decode(ids[:k])) > char
            mid = (lo + hi) // 2
            if len(tok.decode(ids[:mid], skip_special_tokens=False)) > char:
                hi = mid
            else:
                lo = mid + 1
        t_star = lo
        close_id = tok.convert_tokens_to_ids("</think>")
        end = ids.index(close_id) if close_id in ids else len(ids)
        if t_star < 48 or end - (t_star + 32) < 96:
            print(f"skip {r['id']}: t*={t_star} end={end}")
            continue
        p_ids = prompt_ids(tok, probs[r["id"]]["problem"], thinking=True)
        s = len(p_ids)
        res = residuals(model, torch.tensor([p_ids + ids[:end]]), LAYERS)
        neg_means.append({i: res[i][s : s + t_star].mean(0) for i in LAYERS})
        pos_means.append({i: res[i][s + t_star + 32 : s + end].mean(0) for i in LAYERS})
        used.append({"id": r["id"], "t_star": t_star, "think_end": end})
        free_mps()
    n = len(used)
    print(f"v_ot pairs: {n}  t* = {[u['t_star'] for u in used]}")
    if n < 8:
        raise SystemExit("not enough pairs for v_ot")
    old = load_patch_artifact(RESULTS / "direction_v.pt")
    directions, stats = fit(pos_means, neg_means)
    for i in LAYERS:
        v_rep = old.directions[f"model.layers.{i}.mlp.down_proj"]
        stats[i]["cos_with_v_rep"] = round(float(directions[i] @ v_rep), 3)
        print(f"layer {i:2d}  {stats[i]}", flush=True)
    save_patch_artifact(
        RESULTS / "direction_v_ot.pt",
        {f"model.layers.{i}.mlp.down_proj": directions[i] for i in LAYERS},
        alpha=2.0,
        metadata={
            "model": MODEL_ID,
            "side": "left",
            "space": "residual stream at block output (hidden_states[i+1])",
            "method": "same trace: positions after the gold is first written (+32) vs before it",
            "pairs": n,
        },
    )
    dump(
        RESULTS / "calibration_ot.json",
        {"model": MODEL_ID, "layers": LAYERS, "pairs": used, "layer_stats": stats},
    )
    print("saved results/direction_v_ot.pt and results/calibration_ot.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--extract-ot", action="store_true")
    ap.add_argument("--cap", type=int, default=640)
    args = ap.parse_args()
    model, tok, load_s = load()
    print(f"loaded {MODEL_ID} bf16 in {load_s:.1f}s on {model.device}", flush=True)
    if args.gen:
        rows = gen(model, tok, args.cap)
    else:
        rows = json.loads((RESULTS / "calib_traces.json").read_text())["rows"]
    if args.extract:
        extract(model, tok, rows)
    if args.extract_ot:
        extract_ot(model, tok, rows)


if __name__ == "__main__":
    main()
