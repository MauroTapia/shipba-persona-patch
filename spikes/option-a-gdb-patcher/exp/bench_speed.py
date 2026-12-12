"""Load time and greedy batch-size-1 tok/s for Qwen3-1.7B on this Mac (bf16 and fp16).

Forces exactly TOKENS new tokens (no EOS stop) so runs are comparable. 3 timed runs.
"""

from __future__ import annotations

import platform
import subprocess
import time

import torch
from exp_lib import RESULTS, dump, free_mps, load, render, sync

PROBLEM = "What are the last two digits of $7^{2026}$?"
TOKENS = 256


@torch.no_grad()
def bench(dtype: torch.dtype) -> dict:
    model, tok, load_s = load(dtype)
    enc = tok(render(tok, PROBLEM, thinking=True), return_tensors="pt").to(model.device)
    kw = {
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "eos_token_id": None,
        "pad_token_id": tok.pad_token_id,
    }
    model.generate(**enc, max_new_tokens=16, min_new_tokens=16, **kw)  # warmup
    runs = []
    for _ in range(3):
        sync()
        t0 = time.perf_counter()
        out = model.generate(**enc, max_new_tokens=TOKENS, min_new_tokens=TOKENS, **kw)
        sync()
        dt = time.perf_counter() - t0
        n = out.shape[1] - enc["input_ids"].shape[1]
        runs.append(round(n / dt, 2))
    res = {
        "dtype": str(dtype).replace("torch.", ""),
        "batch_size": 1,
        "new_tokens": TOKENS,
        "prompt_tokens": int(enc["input_ids"].shape[1]),
        "load_s": round(load_s, 2),
        "tok_s_runs": runs,
        "tok_s_median": sorted(runs)[1],
        "mps_alloc_gb": round(torch.mps.current_allocated_memory() / 1e9, 2),
        "mps_driver_gb": round(torch.mps.driver_allocated_memory() / 1e9, 2),
    }
    print(res, flush=True)
    del model
    free_mps()
    return res


if __name__ == "__main__":
    chip = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    mem = int(
        subprocess.run(
            ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True
        ).stdout.strip()
    )
    out = {
        "machine": chip,
        "ram_gb": round(mem / 2**30, 1),
        "macos": platform.mac_ver()[0],
        "torch": torch.__version__,
        "device": "mps",
        "decoding": "greedy, HF generate, KV cache on",
        "results": [bench(torch.bfloat16), bench(torch.float16)],
    }
    dump(RESULTS / "speed_m5_mps.json", out)
