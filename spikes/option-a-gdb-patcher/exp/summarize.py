"""Print the markdown tables for docs/exp-01 straight from the raw JSON results.

Usage: python summarize.py
"""

from __future__ import annotations

import json

from exp_lib import RESULTS, aggregate


def load(name: str) -> dict:
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else {"arms": {}}


def line(label: str, agg: dict) -> str:
    return (
        f"| {label} | {agg['passes']}/{agg['n']} ({100 * agg['acc']:.1f}%) | {agg['avg_tokens']:.1f} | "
        f"{agg['loops']}/{agg['n']} ({100 * agg['loop_rate']:.1f}%) | {agg['cap_hits']}/{agg['n']} | "
        f"{agg['closed_think']}/{agg['n']} | {agg['avg_rep_rate']:.4f} | {agg['seconds']} | {agg['tok_s']} |"
    )


HEAD = (
    "| Arm | math_verify | Avg tokens | Loops (20-gram x3) | Cap hits | Closed think | Avg rep rate | Seconds | tok/s |\n"
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
)


def subset(arm: dict, ids: list[str]) -> dict:
    return aggregate([r for r in arm["rows"] if r["id"] in ids])


def main() -> None:
    base = load("eval_baselines.json")["arms"]
    print("## Baselines (all 12)\n")
    print(HEAD)
    for k, v in base.items():
        print(line(k, v["agg"]))

    for fname, dname in (("screen_vrep.json", "v_rep"), ("screen_vot.json", "v_ot")):
        s = load(fname)
        if not s["arms"]:
            continue
        ids = s["ids"]
        print(f"\n## Screen {dname} on {','.join(ids)}\n")
        print(HEAD)
        for k in ("base", "harness"):
            if k in base:
                print(line(f"{k} (same ids)", subset(base[k], ids)))
        for k, v in s["arms"].items():
            print(line(f"{dname} {k}", v["agg"]))
        print("\nper-prompt tokens / pass:")
        for k, v in s["arms"].items():
            print(
                f"  {dname} {k}: "
                + "  ".join(
                    f"{r['id']}:{r['tokens']}{'P' if r['pass'] else ''}{'L' if r['loop'] else ''}"
                    for r in v["rows"]
                )
            )

    for fname in sorted(p.name for p in RESULTS.glob("full_*.json")):
        f = load(fname)
        print(f"\n## Full 4-arm: {fname}\n")
        print(HEAD)
        for k in ("base", "harness"):
            print(line(k, base[k]["agg"]))
        for k, v in f["arms"].items():
            print(line(k, v["agg"]) + f"  ||dW||_F={v.get('delta_fro')}")
        print("\nper prompt (tokens, P=pass, L=loop):")
        arms = {"base": base["base"], "harness": base["harness"], **f["arms"]}
        ids = [r["id"] for r in base["base"]["rows"]]
        print("| id | " + " | ".join(arms) + " |")
        print("| --- |" + " ---: |" * len(arms))
        for i in ids:
            cells = []
            for a in arms.values():
                r = next(x for x in a["rows"] if x["id"] == i)
                cells.append(
                    f"{r['tokens']}{' P' if r['pass'] else ''}{' L' if r['loop'] else ''}"
                )
            print(f"| {i} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
