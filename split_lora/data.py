"""Training data for Stage 0: JSONL -> (input_ids, pre-shifted labels).

Each line is either ``{"prompt": ..., "completion": ...}`` (loss only on the
completion) or ``{"text": ...}`` (loss on every token). Labels are shifted
here (``labels[t] = ids[t+1]``), prompt positions are ``-100``. Batches are
right-padded; with causal attention, right padding never changes the loss of
real tokens, so no attention mask has to cross the wire.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

IGNORE = -100


def load_tokenizer(model_dir: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir)


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    for i, line in enumerate(Path(path).read_text().splitlines()):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not ("text" in row or ("prompt" in row and "completion" in row)):
            raise ValueError(f"{path}:{i + 1}: need 'text' or 'prompt'+'completion'")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def encode_row(tok, row: dict, max_len: int) -> tuple[list[int], list[int]]:
    if "text" in row:
        ids = tok(row["text"])["input_ids"][: max_len + 1]
        sup = [True] * len(ids)
    else:
        p = tok(row["prompt"])["input_ids"]
        c = tok(row["completion"], add_special_tokens=False)["input_ids"]
        if tok.eos_token_id is not None:
            c = c + [tok.eos_token_id]
        ids = (p + c)[: max_len + 1]
        sup = ([False] * len(p) + [True] * len(c))[: max_len + 1]
    x = ids[:-1]
    y = [ids[t + 1] if sup[t + 1] else IGNORE for t in range(len(ids) - 1)]
    return x, y


class JsonlBatches:
    def __init__(self, tok, path: str | Path, batch: int = 1, max_len: int = 256, seed: int = 0, pad_id: int | None = None):
        self.rows = [encode_row(tok, r, max_len) for r in read_jsonl(path)]
        self.batch = batch
        self.pad = pad_id if pad_id is not None else (tok.pad_token_id if tok.pad_token_id is not None else 0)
        self.order = list(range(len(self.rows)))
        random.Random(seed).shuffle(self.order)

    def __len__(self) -> int:
        return len(self.rows)

    def __call__(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        idx = [self.order[(i * self.batch + j) % len(self.order)] for j in range(self.batch)]
        rows = [self.rows[k] for k in idx]
        t = max(len(x) for x, _ in rows)
        ids = np.full((len(rows), t), self.pad, np.int64)
        lab = np.full((len(rows), t), IGNORE, np.int64)
        for r, (x, y) in enumerate(rows):
            ids[r, : len(x)] = x
            lab[r, : len(y)] = y
        return ids, lab
