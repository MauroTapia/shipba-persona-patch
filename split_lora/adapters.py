"""Per-stage LoRA adapters: ``stage{N}_lora.safetensors`` + ``stage{N}_manifest.json``.

Each machine saves and loads only its own slice. Tensor names are canonical
(``layers.{global_index}.<module path>.lora_A|lora_B``), so a file says which
global layers it belongs to regardless of how the model was cut.

The manifest pins what must match on reload: layer range, rank, alpha,
model fingerprint. A mismatch is a clear error, never a silent partial load.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from . import safetensors_io
from .stages.base import Segment


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def paths(directory: str | Path, stage: int) -> tuple[Path, Path]:
    d = Path(directory).expanduser()
    return d / f"stage{stage}_lora.safetensors", d / f"stage{stage}_manifest.json"


def save_stage(seg: Segment, directory: str | Path, stage: int) -> dict:
    st, mf = paths(directory, stage)
    st.parent.mkdir(parents=True, exist_ok=True)
    s = seg.spec
    state = seg.lora_state()
    meta = {"stage": stage, "layers": f"{s.a}:{s.b}", "r": s.lora_r, "alpha": s.lora_alpha, "model": s.model_id, "fingerprint": s.fingerprint}
    tmp = st.with_suffix(".tmp")
    safetensors_io.save(state, tmp, metadata=meta)
    os.replace(tmp, st)
    manifest = {
        "format": "split-lora-adapter/1",
        "stage": stage,
        "layers": [s.a, s.b],
        "n_layers": s.n_layers,
        "rank": s.lora_r,
        "alpha": s.lora_alpha,
        "model": s.model_id,
        "fingerprint": s.fingerprint,
        "backend": seg.backend,
        "targets": list(s.targets),
        "tensors": len(state),
        "params": int(sum(v.size for v in state.values())),
        "file": st.name,
        "bytes": st.stat().st_size,
        "sha256": _sha256(st),
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    mf.write_text(json.dumps(manifest, indent=1))
    return {"stage": stage, "path": str(st), "bytes": manifest["bytes"], "sha256": manifest["sha256"], "tensors": len(state)}


def read_manifest(directory: str | Path, stage: int) -> dict:
    _, mf = paths(directory, stage)
    if not mf.exists():
        raise FileNotFoundError(f"no adapter manifest for stage {stage} in {directory} ({mf.name})")
    return json.loads(mf.read_text())


def load_stage(seg: Segment, directory: str | Path, stage: int) -> dict:
    m = read_manifest(directory, stage)
    s = seg.spec
    problems = []
    if list(m["layers"]) != [s.a, s.b]:
        problems.append(f"layers {m['layers']} != {[s.a, s.b]}")
    if int(m["rank"]) != s.lora_r:
        problems.append(f"rank {m['rank']} != {s.lora_r}")
    if float(m["alpha"]) != float(s.lora_alpha):
        problems.append(f"alpha {m['alpha']} != {s.lora_alpha}")
    if m.get("fingerprint") and s.fingerprint and m["fingerprint"] != s.fingerprint:
        problems.append(f"model fingerprint {m['fingerprint']} != {s.fingerprint}")
    if problems:
        raise ValueError(f"adapter in {directory} does not fit stage {stage}: " + "; ".join(problems))
    st, _ = paths(directory, stage)
    if _sha256(st) != m["sha256"]:
        raise ValueError(f"{st} sha256 does not match its manifest (corrupt or replaced)")
    state, _ = safetensors_io.load(st)
    seg.load_lora_state(state)
    return {"stage": stage, "path": str(st), "sha256": m["sha256"], "tensors": len(state)}
