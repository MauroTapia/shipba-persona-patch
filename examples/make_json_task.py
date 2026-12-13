"""Write the message -> JSON task of the Qwen3.8-27B generalisation run as split-lora JSONL.

Reuses the generator in spikes/split_lora_qwen27b_gen/kaggle/run.py (same seeds:
train 1234, held-out 999; held-out templates differ from train templates).
The run also dropped examples longer than 160 tokens; with its data no example
was that long (T_max 123), so taking the first N reproduces the same sets.

    python examples/make_json_task.py            # -> examples/json_task_{train,heldout}.jsonl
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spikes" / "split_lora_qwen27b_gen" / "kaggle"))
import run  # noqa: E402  (module import has no side effects; its main() is guarded)


def write(split: str, n: int, seed: int, path: Path) -> list[dict]:
    rows = run.make_dataset(split, n, seed)[:n]
    with open(path, "w") as f:
        for e in rows:
            f.write(json.dumps({"prompt": e["prompt"], "completion": e["target"]}, ensure_ascii=False) + "\n")
    return rows


if __name__ == "__main__":
    out = Path(__file__).parent
    tr = write("train", 80, 1234, out / "json_task_train.jsonl")
    he = write("held", 20, 999, out / "json_task_heldout.jsonl")
    ref = json.loads((ROOT / "spikes/split_lora_qwen27b_gen/results/results.json").read_text())["data"]
    same = [{"prompt": e["prompt"], "target": e["target"]} for e in tr[:3]] == ref["examples_train"] and [
        {"prompt": e["prompt"], "target": e["target"]} for e in he[:3]
    ] == ref["examples_held"]
    print(f"train {len(tr)}, held-out {len(he)}; first examples match results.json: {same}")
