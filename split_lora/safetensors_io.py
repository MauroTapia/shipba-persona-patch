"""Minimal pure-numpy safetensors reader/writer.

Format: 8-byte little-endian header length N, N bytes of JSON header
(``{name: {"dtype", "shape", "data_offsets": [start, end]}, "__metadata__": {...}}``),
then the raw byte buffer. Offsets are relative to the end of the header.

Used by ``adapters.py`` (works without torch or mlx) and ``fetch.py``
(which only moves bytes and never needs to decode bf16).
"""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from pathlib import Path

import numpy as np

NP_TO_ST = {
    np.dtype("<f4"): "F32",
    np.dtype("<f2"): "F16",
    np.dtype("<f8"): "F64",
    np.dtype("<i8"): "I64",
    np.dtype("<i4"): "I32",
    np.dtype("<i2"): "I16",
    np.dtype("i1"): "I8",
    np.dtype("u1"): "U8",
    np.dtype("bool"): "BOOL",
}
ST_TO_NP = {v: k for k, v in NP_TO_ST.items()}
ST_ITEMSIZE = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8, "I64": 8, "I32": 4, "U32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}


def parse_header(raw: bytes) -> tuple[dict, dict]:
    """Return ``(tensors, metadata)`` from the JSON header bytes."""
    h = json.loads(raw.decode("utf-8"))
    meta = h.pop("__metadata__", {}) or {}
    return h, meta


def build_header(entries: Mapping[str, dict], metadata: Mapping[str, str] | None = None) -> bytes:
    """Serialize a header; pads with spaces to an 8-byte boundary like the reference impl."""
    obj: dict = {}
    if metadata:
        obj["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    obj.update(entries)
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((8 - len(raw) % 8) % 8)
    return struct.pack("<Q", len(raw)) + raw


def read_header(path: str | Path) -> tuple[dict, dict, int]:
    """Return ``(tensors, metadata, data_start)`` for a local file."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        tensors, meta = parse_header(f.read(n))
    return tensors, meta, 8 + n


def save(tensors: Mapping[str, np.ndarray], path: str | Path, metadata: Mapping[str, str] | None = None) -> None:
    entries, chunks, off = {}, [], 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        dt = NP_TO_ST.get(arr.dtype.newbyteorder("<") if arr.dtype.byteorder == ">" else arr.dtype)
        if dt is None:
            raise TypeError(f"unsupported dtype {arr.dtype} for {name}")
        raw = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
        entries[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    with open(path, "wb") as f:
        f.write(build_header(entries, metadata))
        for c in chunks:
            f.write(c)


def load(path: str | Path) -> tuple[dict[str, np.ndarray], dict]:
    """Load all tensors as numpy (BF16 is widened to float32)."""
    tensors, meta, start = read_header(path)
    out: dict[str, np.ndarray] = {}
    with open(path, "rb") as f:
        for name, e in tensors.items():
            a, b = e["data_offsets"]
            f.seek(start + a)
            raw = f.read(b - a)
            if e["dtype"] == "BF16":
                u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
                arr = u.view(np.float32)
            else:
                arr = np.frombuffer(raw, dtype=ST_TO_NP[e["dtype"]])
            out[name] = arr.reshape(e["shape"]).copy()
    return out, meta
