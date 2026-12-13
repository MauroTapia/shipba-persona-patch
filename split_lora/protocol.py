"""SBC1 binary tensor framing (H_K forward, dL/dH_K back).

Byte-compatible with ``spikes/option-c-split-lora/protocol.py`` and the
Kaggle kernels in ``spikes/split_lora_qwen27b_gen``.

One message = one HTTP body:

    b"SBC1"                      4 bytes magic
    header_len                   uint32 little-endian
    header                       UTF-8 JSON, header_len bytes
    payload                      raw little-endian tensor bytes, back to back

The JSON header is::

    {"v": 1,
     "meta": {...free-form, e.g. loss, step, wire...},
     "tensors": [{"name": "h", "dtype": "float16", "shape": [1, 256, 5120],
                  "offset": 0, "nbytes": 2621440}, ...]}

No pickle, no base64, no npz. A header is a few hundred bytes; the payload
is exactly ``prod(shape) * itemsize`` per tensor. That is the number the
bandwidth math in RFC-03 uses.

Wire precision: float tensors are cast to the requested wire dtype
(``fp32`` or ``fp16``) on encode. Integer tensors (labels, input ids) are
never cast. Decoding returns the wire dtype; the caller upcasts to its
compute dtype.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from typing import Any

import numpy as np

MAGIC = b"SBC1"
VERSION = 1
CONTENT_TYPE = "application/x-shipba-tensors"

WIRE_DTYPES: dict[str, np.dtype] = {
    "fp32": np.dtype("<f4"),
    "fp16": np.dtype("<f2"),
}

_ALLOWED = {
    "float32": np.dtype("<f4"),
    "float16": np.dtype("<f2"),
    "int64": np.dtype("<i8"),
    "int32": np.dtype("<i4"),
}

_MAX_HEADER = 1 << 20


class ProtocolError(ValueError):
    """Malformed or unsupported frame."""


def _wire_array(arr: np.ndarray, wire: str) -> np.ndarray:
    if wire not in WIRE_DTYPES:
        raise ProtocolError(f"unknown wire dtype {wire!r}; expected one of {sorted(WIRE_DTYPES)}")
    if np.issubdtype(arr.dtype, np.floating):
        target = WIRE_DTYPES[wire]
    elif np.issubdtype(arr.dtype, np.integer):
        target = np.dtype("<i8") if arr.dtype.itemsize > 4 else np.dtype("<i4")
    else:
        raise ProtocolError(f"unsupported dtype {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=target)


def encode(tensors: Mapping[str, np.ndarray], meta: Mapping[str, Any] | None = None, wire: str = "fp32") -> bytes:
    """Serialize named arrays + JSON meta into one frame."""
    entries = []
    chunks = []
    offset = 0
    for name, value in tensors.items():
        arr = _wire_array(np.asarray(value), wire)
        raw = arr.tobytes(order="C")
        entries.append(
            {
                "name": str(name),
                "dtype": arr.dtype.name,
                "shape": [int(s) for s in arr.shape],
                "offset": offset,
                "nbytes": len(raw),
            }
        )
        chunks.append(raw)
        offset += len(raw)
    header = json.dumps(
        {"v": VERSION, "meta": dict(meta or {}), "tensors": entries},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return b"".join([MAGIC, struct.pack("<I", len(header)), header, *chunks])


def decode(frame: bytes) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Parse a frame. Validates magic, sizes and dtypes; never executes data."""
    if len(frame) < 8 or frame[:4] != MAGIC:
        raise ProtocolError("bad magic")
    (hlen,) = struct.unpack("<I", frame[4:8])
    if hlen > _MAX_HEADER or 8 + hlen > len(frame):
        raise ProtocolError("bad header length")
    try:
        header = json.loads(frame[8 : 8 + hlen].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"bad header json: {exc}") from exc
    if header.get("v") != VERSION:
        raise ProtocolError(f"unsupported version {header.get('v')!r}")
    body = memoryview(frame)[8 + hlen :]
    out: dict[str, np.ndarray] = {}
    for entry in header.get("tensors", []):
        dtype = _ALLOWED.get(entry.get("dtype"))
        if dtype is None:
            raise ProtocolError(f"dtype not allowed: {entry.get('dtype')!r}")
        shape = tuple(int(s) for s in entry["shape"])
        if any(s < 0 for s in shape):
            raise ProtocolError("negative dim")
        n = int(np.prod(shape, dtype=np.int64)) if shape else 1
        nbytes = int(entry["nbytes"])
        off = int(entry["offset"])
        if nbytes != n * dtype.itemsize or off < 0 or off + nbytes > len(body):
            raise ProtocolError(f"size mismatch for {entry.get('name')!r}")
        out[entry["name"]] = np.frombuffer(body[off : off + nbytes], dtype=dtype).reshape(shape).copy()
    return out, dict(header.get("meta", {}))


def payload_bytes(shape: tuple[int, ...], wire: str) -> int:
    """Raw tensor bytes for one float tensor of ``shape`` at ``wire`` precision."""
    return int(np.prod(shape, dtype=np.int64)) * WIRE_DTYPES[wire].itemsize
