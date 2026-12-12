"""Rank-1 edits for a matrix that writes into the residual stream.

The Sunday demo bakes this into ``down_proj`` of ``Qwen/Qwen3-1.7B``
(layers 15–18). That matrix is ``nn.Linear(intermediate, hidden)`` with
weight shape ``(2048, 6144)``: rows live in the residual stream, which is
the output of ``down_proj``. The edit is therefore a **left** multiply,

    W' = (I - alpha * v v^T) W = W - alpha * v (v^T W)

with ``||v||_2 = 1``.

* ``alpha = 1`` orthogonal-projects the ``v`` component out: ``v^T W' = 0``.
* ``alpha = 2`` is the Householder reflection ``I - s v^T`` with ``s = 2v``.
  It flips the component, ``v^T W' = -v^T W``, and leaves every direction
  orthogonal to ``v`` untouched. This is the edit in the verified greedy
  run (accuracy stays, the repetition loop drops).

If ``v`` has length ``in_features`` instead, the same formula is applied
on the right, ``W' = W (I - alpha v v^T)``. A square matrix defaults to
the left / ``down_proj`` side. Pass ``side`` to force it.

``float16`` and ``bfloat16`` weights are edited in ``float32`` and cast
back, so a GPU bake does not run the outer product in half precision.
``float32`` and ``float64`` stay in their own dtype, which is what the
tests use for exact identities.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

FORMAT = "shipba.rank1_patch.v1"


def compute_direction(pos_acts: torch.Tensor, neg_acts: torch.Tensor) -> torch.Tensor:
    """Unit vector from positive activations toward the contrast.

    ``v = normalize(mean(pos) - mean(neg))``. Rows are examples and columns
    are the residual dimension. A 1-D tensor is one example. Lists of
    vectors are stacked. The positive set is the behavior we want the
    breakpoint to see (the repetition loop); the negative set is clean
    generations.
    """
    pos = _mean_rows(pos_acts)
    neg = _mean_rows(neg_acts)
    if pos.shape != neg.shape:
        raise ValueError(f"pos mean {tuple(pos.shape)} != neg mean {tuple(neg.shape)}")
    diff = pos - neg
    return _as_unit(diff)


def apply_rank1_reflection(
    weight: torch.Tensor,
    v: torch.Tensor,
    alpha: float = 2.0,
    side: str | None = None,
) -> torch.Tensor:
    """Return ``W' = W - alpha * (v v^T) W`` (or the right-multiply form).

    Does not mutate ``weight``. ``v`` is re-normalized. See the module
    docstring for which side matches ``down_proj``.
    """
    prepared, vec, resolved = _prepare(weight, v, side)
    delta = _rank1_delta(prepared, vec, alpha, resolved)
    edited = prepared - delta
    return edited.to(dtype=weight.dtype)


def apply_random_control(
    weight: torch.Tensor,
    v: torch.Tensor,
    alpha: float = 2.0,
    seed: int = 42,
    side: str | None = None,
) -> torch.Tensor:
    """Same-sized edit along a random direction orthogonal to ``v``.

    Draws a unit vector ``r`` with ``r · v = 0``, builds the rank-1 update
    at the same ``alpha``, then rescales that update so

        ||W'_rand - W||_F == ||W'_patch - W||_F

    exactly in the compute dtype (the parity is by construction; half
    precision weights are cast back afterwards). The direction of the
    control stays orthogonal to ``v``. This is the scientific control for
    the live 4-arm table: same Frobenius kick, wrong axis, the loop returns.
    """
    prepared, vec, resolved = _prepare(weight, v, side)
    patched = _rank1_delta(prepared, vec, alpha, resolved)
    target = torch.linalg.matrix_norm(patched, ord="fro")
    if float(target) <= 1e-12:
        return weight.detach().clone()

    direction, _scale = _matched_random_delta(
        prepared, vec, alpha, resolved, target, seed
    )
    edited = prepared - direction
    return edited.to(dtype=weight.dtype)


def bake_linear_(
    module: torch.nn.Linear,
    v: torch.Tensor,
    alpha: float = 2.0,
    side: str | None = None,
    kind: str = "patch",
    seed: int = 42,
) -> torch.Tensor:
    """Write a patch or a random control into ``module.weight`` in place.

    Returns the new weight. ``kind`` is ``"patch"`` or ``"random"``.
    """
    if kind == "patch":
        edited = apply_rank1_reflection(module.weight, v, alpha=alpha, side=side)
    elif kind == "random":
        edited = apply_random_control(module.weight, v, alpha=alpha, seed=seed, side=side)
    else:
        raise ValueError(f"kind must be 'patch' or 'random', got {kind!r}")
    with torch.no_grad():
        module.weight.copy_(edited)
    return edited


@dataclass
class PatchArtifact:
    """Compact patch: layer name -> unit vector, plus alpha and metadata.

    The file stores directions, not the edited matrices. On Qwen3-1.7B that
    is four vectors of 2048 floats (tens of KB), which is the whole bake.
    """

    directions: dict[str, torch.Tensor]
    alpha: float
    metadata: dict


def save_patch_artifact(
    path: str | Path,
    directions: Mapping[str, torch.Tensor],
    alpha: float,
    metadata: Mapping[str, object] | None = None,
) -> None:
    """Save layer names, ``v``, ``alpha`` and metadata to ``.pt`` or ``.safetensors``."""
    path = Path(path)
    artifact = PatchArtifact(
        directions={name: _as_unit(vec).cpu().contiguous() for name, vec in directions.items()},
        alpha=float(alpha),
        metadata=dict(metadata or {}),
    )
    if not artifact.directions:
        raise ValueError("refusing to save an empty patch")
    suffix = path.suffix.lower()
    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".pt":
        _save_pt(path, artifact)
    elif suffix == ".safetensors":
        _save_safetensors(path, artifact)
    else:
        raise ValueError(f"unsupported artifact suffix {suffix!r}; use .pt or .safetensors")


def load_patch_artifact(path: str | Path) -> PatchArtifact:
    """Load a patch written by :func:`save_patch_artifact`."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pt":
        return _load_pt(path)
    if suffix == ".safetensors":
        return _load_safetensors(path)
    raise ValueError(f"unsupported artifact suffix {suffix!r}; use .pt or .safetensors")


def apply_patch_artifact(
    weights: Mapping[str, torch.Tensor],
    artifact: PatchArtifact,
    side: str | None = None,
) -> dict[str, torch.Tensor]:
    """Return edited copies of the weights named in the artifact.

    Does not mutate the input tensors. Names absent from the artifact are
    copied through unchanged. A name in the artifact that is missing from
    ``weights`` raises ``KeyError``.
    """
    missing = [name for name in artifact.directions if name not in weights]
    if missing:
        raise KeyError(f"artifact layers not in weights: {missing}")
    out: dict[str, torch.Tensor] = {}
    for name, weight in weights.items():
        direction = artifact.directions.get(name)
        if direction is None:
            out[name] = weight.detach().clone()
            continue
        out[name] = apply_rank1_reflection(weight, direction, alpha=artifact.alpha, side=side)
    return out


def _mean_rows(acts: torch.Tensor | list) -> torch.Tensor:
    if isinstance(acts, (list, tuple)):
        if not acts:
            raise ValueError("activation list is empty")
        acts = torch.stack([torch.as_tensor(row).reshape(-1) for row in acts])
    tensor = torch.as_tensor(acts).detach()
    if tensor.ndim == 1:
        return tensor
    if tensor.ndim == 2:
        if tensor.shape[0] == 0:
            raise ValueError("activation batch is empty")
        return tensor.mean(dim=0)
    raise ValueError(f"activations must be 1D or 2D, got shape {tuple(tensor.shape)}")


def _as_unit(v: torch.Tensor) -> torch.Tensor:
    vec = v.detach().reshape(-1)
    norm = torch.linalg.vector_norm(vec)
    if float(norm) < 1e-12:
        raise ValueError("direction norm is zero")
    return vec / norm


def _compute_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


def _prepare(
    weight: torch.Tensor, v: torch.Tensor, side: str | None
) -> tuple[torch.Tensor, torch.Tensor, str]:
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D (out, in), got {tuple(weight.shape)}")
    compute = _compute_dtype(weight.dtype)
    prepared = weight.detach().to(dtype=compute)
    vec = _as_unit(v.to(device=weight.device, dtype=compute))
    resolved = _resolve_side(prepared, vec, side)
    return prepared, vec, resolved


def _resolve_side(weight: torch.Tensor, v: torch.Tensor, side: str | None) -> str:
    out_features, in_features = weight.shape
    length = v.shape[0]
    if side is not None:
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        expected = out_features if side == "left" else in_features
        if length != expected:
            raise ValueError(
                f"side={side} needs v of length {expected}, got {length} "
                f"for weight {tuple(weight.shape)}"
            )
        return side
    matches_out = length == out_features
    matches_in = length == in_features
    if matches_out and not matches_in:
        return "left"
    if matches_in and not matches_out:
        return "right"
    if matches_out and matches_in:
        # Square block in the synthetic smoke test, and the down_proj rule.
        return "left"
    raise ValueError(
        f"v has length {length} but weight is {(out_features, in_features)}; "
        "pass side='left' (v in out_features, down_proj) or side='right'"
    )


def _rank1_delta(weight: torch.Tensor, v: torch.Tensor, alpha: float, side: str) -> torch.Tensor:
    scale = float(alpha)
    if side == "left":
        # v^T W is a row in input space. Outer with v spreads it over outputs.
        projected = v @ weight
        return scale * torch.outer(v, projected)
    projected = weight @ v
    return scale * torch.outer(projected, v)


def _matched_random_delta(
    weight: torch.Tensor,
    v: torch.Tensor,
    alpha: float,
    side: str,
    target: torch.Tensor,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    last_error: Exception | None = None
    for attempt in range(8):
        direction = _random_unit_orthogonal(v, seed + attempt)
        delta = _rank1_delta(weight, direction, alpha, side)
        current = torch.linalg.matrix_norm(delta, ord="fro")
        if float(current) <= 1e-12:
            last_error = ValueError("random rank-1 update has ~0 Frobenius norm")
            continue
        scaled = delta * (target / current)
        # One correction absorbs the roundoff of the multiply.
        scaled = scaled * (target / torch.linalg.matrix_norm(scaled, ord="fro"))
        return scaled, direction
    raise RuntimeError("could not draw a non-zero random control") from last_error


def _random_unit_orthogonal(v: torch.Tensor, seed: int) -> torch.Tensor:
    # The seed is consumed on CPU so Mac, CPU and CUDA draws match.
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    draw = torch.randn(v.numel(), dtype=torch.float64, generator=generator)
    direction = draw.to(device=v.device, dtype=v.dtype)
    direction = direction - torch.dot(direction, v) * v
    direction = direction - torch.dot(direction, v) * v
    norm = torch.linalg.vector_norm(direction)
    if float(norm) < 1e-12:
        raise ValueError("random draw collapsed onto v")
    return direction / norm


def _save_pt(path: Path, artifact: PatchArtifact) -> None:
    payload = {
        "format": FORMAT,
        "alpha": artifact.alpha,
        "layer_names": list(artifact.directions),
        "metadata_json": json.dumps(artifact.metadata),
        "directions": artifact.directions,
    }
    torch.save(payload, path)


def _load_pt(path: Path) -> PatchArtifact:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, TypeError):
        payload = torch.load(path, map_location="cpu", weights_only=False)
    return _artifact_from_payload(payload)


def _artifact_from_payload(payload: Mapping[str, object]) -> PatchArtifact:
    if payload.get("format") != FORMAT:
        raise ValueError(f"unknown patch format {payload.get('format')!r}")
    names = list(payload["layer_names"])
    stored = payload["directions"]
    if not isinstance(stored, dict):
        raise TypeError("patch directions must be a dict of layer name -> vector")
    directions = {name: _as_unit(stored[name]) for name in names}
    metadata = json.loads(str(payload.get("metadata_json") or "{}"))
    return PatchArtifact(directions=directions, alpha=float(payload["alpha"]), metadata=metadata)


def _save_safetensors(path: Path, artifact: PatchArtifact) -> None:
    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise ImportError(
            "saving .safetensors needs the safetensors package (pip install safetensors)"
        ) from exc
    tensors = {f"v.{name}": vec for name, vec in artifact.directions.items()}
    tensors["alpha"] = torch.tensor(artifact.alpha, dtype=torch.float64)
    header = {
        "format": FORMAT,
        "layer_names": json.dumps(list(artifact.directions)),
        "metadata": json.dumps(artifact.metadata),
    }
    save_file(tensors, str(path), metadata=header)


def _load_safetensors(path: Path) -> PatchArtifact:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError(
            "loading .safetensors needs the safetensors package (pip install safetensors)"
        ) from exc
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        header = handle.metadata() or {}
        if header.get("format") != FORMAT:
            raise ValueError(f"unknown patch format {header.get('format')!r}")
        names = json.loads(header["layer_names"])
        directions = {name: _as_unit(handle.get_tensor(f"v.{name}")) for name in names}
        alpha = float(handle.get_tensor("alpha").item())
        metadata = json.loads(header.get("metadata") or "{}")
    return PatchArtifact(directions=directions, alpha=alpha, metadata=metadata)
