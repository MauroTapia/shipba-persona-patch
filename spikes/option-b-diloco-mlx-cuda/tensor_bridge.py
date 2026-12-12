"""Canonical LoRA wire format between Hugging Face PEFT and MLX.

PEFT (PyTorch) stores::

    lora_A.weight  (r, in_features)
    lora_B.weight  (out_features, r)
    y = W x + scale * B (A x)

MLX ``mlx_lm.tuner.lora.LoRALinear`` stores::

    lora_a  (in_features, r)
    lora_b  (r, out_features)
    y = linear(x) + scale * (x @ lora_a) @ lora_b

and fuses ``(scale * lora_b.T) @ lora_a.T`` into a weight of shape
``(out_features, in_features)``. Both factors are transposed; the base
``nn.Linear`` weight is already ``(out, in)`` on both sides and is not
part of the DiLoCo payload.

The canonical state used on the wire is the PEFT layout, float32 by
default, with wrapper prefixes removed:

    base_model.model.<module>.lora_A.default.weight
        -> <module>.lora_A.weight

``LoRASwitchLinear`` (MoE) uses a different rank axis and is rejected.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from collections.abc import Mapping

import numpy as np

_PEFT_PREFIX = "base_model.model."
_PT_KEY = re.compile(
    r"^(?P<module>.*)\.lora_(?P<which>A|B)(?:\.(?P<adapter>[A-Za-z0-9_-]+))?\.weight$"
)
_MLX_KEY = re.compile(r"^(?P<module>.*)\.lora_(?P<which>a|b)$")

_WHICH_TO_CANON = {"A": "A", "B": "B", "a": "A", "b": "B"}
_CANON_TO_MLX = {"A": "a", "B": "b"}


class BridgeError(ValueError):
    """Raised when a LoRA state cannot be mapped onto the canonical layout."""


def _strip_peft_prefix(name: str) -> str:
    if name.startswith(_PEFT_PREFIX):
        return name[len(_PEFT_PREFIX) :]
    return name


def peft_key_to_canonical(raw_name: str) -> str:
    """Map one PEFT parameter name to its canonical key, without pairing A/B."""
    name = _strip_peft_prefix(raw_name)
    match = _PT_KEY.match(name)
    if match is None:
        raise BridgeError(f"not a PEFT LoRA key: {raw_name}")
    return canonical_key(match.group("module"), match.group("which"))


def canonical_key(module: str, which: str) -> str:
    """``which`` is ``A`` or ``B``."""
    which = _WHICH_TO_CANON[which]
    return f"{module}.lora_{which}.weight"


def mlx_key(module: str, which: str) -> str:
    return f"{module}.lora_{_CANON_TO_MLX[_WHICH_TO_CANON[which]]}"


def _as_2d_float(name: str, value: np.ndarray) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 2:
        raise BridgeError(
            f"{name} has shape {arr.shape}; this bridge only accepts dense "
            "LoRALinear matrices (MoE LoRASwitchLinear is out of scope)"
        )
    if not np.issubdtype(arr.dtype, np.floating):
        raise BridgeError(f"{name} has non-float dtype {arr.dtype}")
    if not np.isfinite(arr).all():
        raise BridgeError(f"{name} contains a non-finite value")
    return arr


def _transpose(arr: np.ndarray) -> np.ndarray:
    # Contiguous so a later .T.T round-trip compares equal as raw bytes too.
    return np.ascontiguousarray(arr.T)


def pytorch_to_canonical(state: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """PEFT names and layout -> canonical PEFT layout, float64 values preserved.

    The returned arrays are float32 copies. Callers that need the exact
    input dtype for a local matmul should convert before training; the wire
    format is float32 unless ``dumps_state(..., dtype='float16')`` is used.
    """
    out: dict[str, np.ndarray] = {}
    for raw_name, value in state.items():
        name = _strip_peft_prefix(raw_name)
        match = _PT_KEY.match(name)
        if match is None:
            raise BridgeError(f"not a PEFT LoRA key: {raw_name}")
        key = canonical_key(match.group("module"), match.group("which"))
        if key in out:
            raise BridgeError(f"duplicate canonical key {key} from {raw_name}")
        arr = _as_2d_float(raw_name, value)
        out[key] = np.ascontiguousarray(arr, dtype=np.float32)
    if not out:
        raise BridgeError("empty LoRA state")
    _require_pairs(out)
    return out


def canonical_to_pytorch(state: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Canonical state, still in PEFT layout. Validates keys and shapes."""
    return pytorch_to_canonical(state)


def canonical_to_mlx(state: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Canonical PEFT layout -> MLX names and layout (both factors transposed)."""
    canon = pytorch_to_canonical(state)
    out: dict[str, np.ndarray] = {}
    for key, arr in canon.items():
        match = _PT_KEY.match(key)
        if match is None:
            raise BridgeError(f"canonical key missing PEFT suffix: {key}")
        which = match.group("which")
        module = match.group("module")
        out[mlx_key(module, which)] = _transpose(arr)
    return out


def mlx_to_canonical(state: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """MLX names and layout -> canonical PEFT layout (transpose both factors)."""
    staged: dict[str, np.ndarray] = {}
    for raw_name, value in state.items():
        name = _strip_peft_prefix(raw_name)
        match = _MLX_KEY.match(name)
        if match is None:
            raise BridgeError(f"not an MLX LoRA key: {raw_name}")
        key = canonical_key(match.group("module"), match.group("which"))
        if key in staged:
            raise BridgeError(f"duplicate canonical key {key} from {raw_name}")
        arr = _as_2d_float(raw_name, value)
        # Transpose back to (r, in) / (out, r) before the canonical cast.
        staged[key] = _transpose(arr)
    if not staged:
        raise BridgeError("empty LoRA state")
    return pytorch_to_canonical(staged)


def pytorch_to_mlx(state: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return canonical_to_mlx(pytorch_to_canonical(state))


def mlx_to_pytorch(state: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return canonical_to_pytorch(mlx_to_canonical(state))


def _require_pairs(canon: Mapping[str, np.ndarray]) -> None:
    modules_a = set()
    modules_b = set()
    for key in canon:
        match = _PT_KEY.match(key)
        if match is None:
            raise BridgeError(f"bad canonical key {key}")
        bucket = modules_a if match.group("which") == "A" else modules_b
        bucket.add(match.group("module"))
    if modules_a != modules_b:
        missing_b = sorted(modules_a - modules_b)
        missing_a = sorted(modules_b - modules_a)
        raise BridgeError(f"unpaired LoRA modules: missing B {missing_b}, missing A {missing_a}")
    for module in modules_a:
        a = canon[canonical_key(module, "A")]
        b = canon[canonical_key(module, "B")]
        if a.shape[0] != b.shape[1]:
            raise BridgeError(
                f"{module} rank mismatch: lora_A {a.shape} vs lora_B {b.shape} "
                "(expected A (r, in) and B (out, r))"
            )


def max_abs_diff(left: Mapping[str, np.ndarray], right: Mapping[str, np.ndarray]) -> float:
    if set(left) != set(right):
        raise BridgeError(f"key mismatch: {sorted(set(left) ^ set(right))}")
    worst = 0.0
    for key in left:
        diff = np.max(np.abs(np.asarray(left[key], dtype=np.float64) - np.asarray(right[key], dtype=np.float64)))
        worst = max(worst, float(diff))
    return worst


def state_sha256(state: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        arr = np.ascontiguousarray(state[key])
        digest.update(key.encode("utf-8"))
        digest.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
        digest.update(str(arr.dtype).encode("utf-8"))
        digest.update(arr.tobytes())
    return digest.hexdigest()


def dumps_state(state: Mapping[str, np.ndarray], *, dtype: str = "float32") -> bytes:
    """Serialize a canonical (or any float) state to a compressed ``.npz`` blob.

    Array names inside the zip are ``t0..tN`` plus a uint8 ``meta`` JSON
    manifest, so dotted parameter names stay intact.
    """
    if dtype not in ("float32", "float16"):
        raise BridgeError(f"wire dtype must be float32 or float16, got {dtype}")
    if not state:
        raise BridgeError("empty state")
    keys = sorted(state)
    payload: dict[str, np.ndarray] = {}
    for index, key in enumerate(keys):
        arr = _as_2d_float(key, state[key])
        payload[f"t{index}"] = np.ascontiguousarray(arr, dtype=np.dtype(dtype))
    meta = json.dumps({"format": "shipba-diloco-npz-v1", "keys": keys, "dtype": dtype}).encode("utf-8")
    payload["meta"] = np.frombuffer(meta, dtype=np.uint8).copy()
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **payload)
    return buffer.getvalue()


def loads_state(blob: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(blob)) as bundle:
        meta = json.loads(bundle["meta"].tobytes().decode("utf-8"))
        if meta.get("format") != "shipba-diloco-npz-v1":
            raise BridgeError(f"unknown wire format {meta.get('format')}")
        out: dict[str, np.ndarray] = {}
        for index, key in enumerate(meta["keys"]):
            out[key] = np.array(bundle[f"t{index}"], copy=True)
        return out


def dumps_b64(state: Mapping[str, np.ndarray], *, dtype: str = "float32") -> str:
    return base64.b64encode(dumps_state(state, dtype=dtype)).decode("ascii")


def loads_b64(text: str) -> dict[str, np.ndarray]:
    try:
        blob = base64.b64decode(text, validate=True)
    except (ValueError, TypeError) as exc:
        raise BridgeError(f"invalid base64 payload: {exc}") from exc
    return loads_state(blob)


def dumps_safetensors(state: Mapping[str, np.ndarray]) -> bytes:
    """Optional safetensors body. Raises ``BridgeError`` if the package is absent."""
    try:
        from safetensors.numpy import save
    except ImportError as exc:
        raise BridgeError("safetensors is not installed") from exc
    arrays = {key: np.ascontiguousarray(np.asarray(value), dtype=np.float32) for key, value in state.items()}
    return save(arrays)


def loads_safetensors(blob: bytes) -> dict[str, np.ndarray]:
    try:
        from safetensors.numpy import load
    except ImportError as exc:
        raise BridgeError("safetensors is not installed") from exc
    raw = load(blob)
    return {key: np.array(value, copy=True) for key, value in raw.items()}


def subtract_state(start: Mapping[str, np.ndarray], end: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """DiLoCo pseudo-gradient ``Δθ = θ_start - θ_end`` in a shared layout."""
    if set(start) != set(end):
        raise BridgeError(f"state key mismatch: {sorted(set(start) ^ set(end))}")
    out: dict[str, np.ndarray] = {}
    for key in start:
        a = np.asarray(start[key], dtype=np.float32)
        b = np.asarray(end[key], dtype=np.float32)
        if a.shape != b.shape:
            raise BridgeError(f"shape mismatch on {key}: {a.shape} vs {b.shape}")
        out[key] = np.ascontiguousarray(a - b)
    return out
