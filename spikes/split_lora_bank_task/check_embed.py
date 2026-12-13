"""Keep the generator embedded in kaggle/run.py identical to examples/make_bank_task.py.

    python spikes/split_lora_bank_task/check_embed.py          # verify (exit 1 on any mismatch)
    python spikes/split_lora_bank_task/check_embed.py --write  # copy the block + refresh EXPECTED_SHA256, then verify

Checks: (1) the text between the BEGIN/END markers is byte-identical in both files; (2) run.py's EXPECTED_SHA256
equals the sha256 of examples/bank_task_*.jsonl and bank_task_fewshot_prefix.txt (regenerate those first with
`python examples/make_bank_task.py --out examples --check`); (3) run.py's own build_bank_data() reproduces them.
Stdlib + numpy only (importing run.py does not load torch).
"""

import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "examples" / "make_bank_task.py"
RUN = Path(__file__).resolve().parent / "kaggle" / "run.py"
EX = ROOT / "examples"
BEGIN, END = "# >>> BEGIN bank_task generator >>>\n", "# <<< END bank_task generator <<<\n"
FILES = {"train_jsonl": "bank_task_train.jsonl", "val_jsonl": "bank_task_val.jsonl", "val_small_jsonl": "bank_task_val_small.jsonl",
         "test_jsonl": "bank_task_test.jsonl", "fewshot_prefix": "bank_task_fewshot_prefix.txt"}


def block(text):
    a, b = text.index(BEGIN), text.index(END)
    return text[a : b + len(END)]


def file_hashes():
    h = {k: hashlib.sha256((EX / f).read_bytes()).hexdigest() for k, f in FILES.items()}
    rows = [json.loads(line) for line in (EX / FILES["test_jsonl"]).read_text(encoding="utf-8").splitlines()]
    h["test_prompts"] = hashlib.sha256("\n".join(r["prompt"] for r in rows).encode("utf-8")).hexdigest()
    return h


def main():
    gen, run = GEN.read_text(encoding="utf-8"), RUN.read_text(encoding="utf-8")
    h = file_hashes()
    if "--write" in sys.argv:
        run = run.replace(block(run), block(gen))
        new = "EXPECTED_SHA256 = " + json.dumps(h, indent=4).replace("\n}", ",\n}") + "\n"
        run = re.sub(r"^EXPECTED_SHA256 = \{.*?^\}\n|^EXPECTED_SHA256 = \{\}\n", lambda _: new, run, count=1, flags=re.S | re.M)
        RUN.write_text(run, encoding="utf-8", newline="\n")
        print(f"wrote generator block ({len(block(gen).splitlines())} lines) and EXPECTED_SHA256 into {RUN.relative_to(ROOT)}")
    ok = True
    same = block(gen) == block(RUN.read_text(encoding="utf-8"))
    print(f"{'ok  ' if same else 'FAIL'} generator block identical in run.py and make_bank_task.py")
    ok &= same
    os.environ.setdefault("TEST_MODE", "1")
    spec = importlib.util.spec_from_file_location("bank_run", RUN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    exp_ok = mod.EXPECTED_SHA256 == h
    print(f"{'ok  ' if exp_ok else 'FAIL'} run.py EXPECTED_SHA256 == sha256 of examples/ files")
    ok &= exp_ok
    _, chk = mod.build_bank_data()
    built_ok = all(chk["hashes"][k] == v for k, v in h.items()) and chk["match_expected"]
    print(f"{'ok  ' if built_ok else 'FAIL'} run.py build_bank_data() reproduces the examples/ files byte for byte")
    ok &= built_ok
    for k, v in h.items():
        print(f"     {k:16s} {v}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
