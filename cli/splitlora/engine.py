"""Bridge to the training engine in spikes/option-c-split-lora (Christian's code).

The CLI does not reimplement the engine: it imports the memory calculator for planning and
launches stage1_server.py / stage0_client.py as subprocesses. Point SPLITLORA_ENGINE at the
engine directory if the CLI is installed outside the repo.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

ENGINE_REL = Path("spikes") / "option-c-split-lora"


def engine_dir() -> Path:
    env = os.environ.get("SPLITLORA_ENGINE")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / ENGINE_REL
        if (cand / "stage1_server.py").exists():
            return cand
    raise RuntimeError(
        "No encuentro el motor (spikes/option-c-split-lora). Exportá SPLITLORA_ENGINE=/ruta/al/motor."
    )


def memory_calculator():
    d = str(engine_dir())
    if d not in sys.path:
        sys.path.insert(0, d)
    return importlib.import_module("memory_calculator")


def script(name: str) -> Path:
    return engine_dir() / name
