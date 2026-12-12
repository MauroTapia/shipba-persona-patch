"""Greedy, batch-size-1 arms on the EVAL problems: base, harness, patch, random.

  base     thinking on, original weights
  harness  enable_thinking=False, original weights
  patch    thinking on, W' = W - alpha v v^T W baked into down_proj of ``layers``
  random   thinking on, unit r orthogonal to v, same layers and alpha, update rescaled so
           ||dW_rand||_F == ||dW_patch||_F per layer

Weights are restored (and checked bit-exact) before every arm. Results are written after
every problem, and arms already complete in ``--out`` are skipped, so a crash can resume.

Usage:
  python eval_arms.py --arms base,harness --out results/eval_baselines.json
  python eval_arms.py --configs "15,16,17,18@1.0,1.5,2.0" --kinds patch --ids e01,e02 --out results/screen.json
  python eval_arms.py --configs "15,16,17,18@2.0" --kinds patch,random --out results/full.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exp_lib import (
    DTYPE,
    EXP_DIR,
    MODEL_ID,
    RESULTS,
    Baker,
    aggregate,
    dump,
    free_mps,
    generate_one,
    load,
    render,
    row_for,
)
from problems import EVAL

from math_patch import load_patch_artifact


def parse_configs(text: str) -> list[tuple[list[int], float]]:
    out = []
    for chunk in filter(None, text.split(";")):
        layers, alphas = chunk.split("@")
        for a in alphas.split(","):
            out.append(([int(x) for x in layers.split(",")], float(a)))
    return out


def tag(layers: list[int]) -> str:
    if layers == list(range(layers[0], layers[-1] + 1)):
        return f"L{layers[0]}-{layers[-1]}"
    return "L" + ",".join(map(str, layers))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="", help="comma list of base,harness")
    ap.add_argument(
        "--configs", default="", help='"15,16,17,18@1.0,2.0;20,21,22,23@2.0"'
    )
    ap.add_argument("--kinds", default="patch,random")
    ap.add_argument("--ids", default="", help="subset of EVAL ids (default all)")
    ap.add_argument("--direction", default=str(RESULTS / "direction_v.pt"))
    ap.add_argument("--cap", type=int, default=768)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ids = args.ids.split(",") if args.ids else [p["id"] for p in EVAL]
    items = [p for p in EVAL if p["id"] in ids]
    out_path = Path(args.out)
    report = (
        json.loads(out_path.read_text())
        if out_path.exists()
        else {
            "model": MODEL_ID,
            "dtype": str(DTYPE).replace("torch.", ""),
            "device": "mps",
            "decoding": "greedy, batch size 1, HF generate",
            "cap": args.cap,
            "ids": ids,
            "arms": {},
        }
    )
    if args.configs:
        report["direction"] = str(Path(args.direction).resolve().relative_to(EXP_DIR))

    plan = []  # (name, thinking, kind, layers, alpha)
    for a in filter(None, args.arms.split(",")):
        plan.append((a, a != "harness", "none", [], 0.0))
    for layers, alpha in parse_configs(args.configs):
        for kind in args.kinds.split(","):
            plan.append((f"{kind}_{tag(layers)}_a{alpha}", True, kind, layers, alpha))

    model, tok, load_s = load()
    print(f"loaded in {load_s:.1f}s", flush=True)
    art = load_patch_artifact(args.direction) if args.configs else None
    all_layers = sorted({i for _, _, _, layers, _ in plan for i in layers})
    baker = Baker(model, all_layers) if all_layers else None
    dirs = (
        {i: art.directions[f"model.layers.{i}.mlp.down_proj"] for i in all_layers}
        if art
        else {}
    )

    for name, thinking, kind, layers, alpha in plan:
        prev = report["arms"].get(name)
        done = {r["id"]: r for r in prev["rows"]} if prev else {}
        if prev and all(i in done for i in ids):
            print(f"skip {name} (done)")
            continue
        extra = {"kind": kind, "layers": layers, "alpha": alpha, "thinking": thinking}
        if baker:
            baker.restore()
            baker.assert_clean()
        if kind in ("patch", "random"):
            baker.bake(layers, dirs, alpha, kind, seed=args.seed)
            extra["delta_fro"] = baker.delta_fro(layers)
            extra["seed"] = args.seed if kind == "random" else None
        rows = []
        for item in items:
            if item["id"] in done:
                rows.append(done[item["id"]])
                continue
            g = generate_one(
                model, tok, render(tok, item["problem"], thinking), args.cap
            )
            r = row_for(tok, g, item, thinking, args.cap)
            rows.append(r)
            print(
                f"  {name:<22} {r['id']}  tok={r['tokens']:4d}  pass={r['pass']!s:5}  loop={r['loop']!s:5}"
                f"  closed={r['closed_think']!s:5}  rep={r['rep_rate']:.3f}  {r['tok_s']} tok/s",
                flush=True,
            )
            report["arms"][name] = {**extra, "agg": aggregate(rows), "rows": rows}
            dump(out_path, report)
            free_mps()
        agg = aggregate(rows)
        report["arms"][name] = {**extra, "agg": agg, "rows": rows}
        dump(out_path, report)
        print(
            f"== {name:<22} pass={agg['passes']}/{agg['n']}  avg_tok={agg['avg_tokens']:.1f}  loops={agg['loops']}"
            f"  cap_hits={agg['cap_hits']}  closed={agg['closed_think']}  {agg['tok_s']} tok/s",
            flush=True,
        )
    if baker:
        baker.restore()
        baker.assert_clean()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
