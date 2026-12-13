"""Per-machine settings saved by ``split-lora setup``: the shared token, this machine's name, memory to donate.

Lives outside the repo (``~/.config/split-lora/config.json``, mode 600; override with ``SPLIT_LORA_CONFIG``).
Flags and environment variables always win over the file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def path() -> Path:
    return Path(os.environ.get("SPLIT_LORA_CONFIG") or Path.home() / ".config" / "split-lora" / "config.json")


def load() -> dict:
    try:
        return json.loads(path().read_text())
    except (OSError, ValueError):
        return {}


def save(cfg: dict) -> Path:
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.touch(mode=0o600, exist_ok=True)
    p.chmod(0o600)  # it holds the token
    p.write_text(json.dumps(cfg, indent=1) + "\n")
    return p
