"""Memory-aware auto-slicer: given nodes in chain order, cut ``0:L`` into contiguous slices.

Units: memory budgets and peaks are **GiB** (2**30 bytes; ``8G`` means 8 GiB of the
node's RAM/VRAM donated to the job). Downloads are **GB** (10**9 bytes), the unit
Hugging Face and ``split-lora fetch --dry-run`` report.

Cost model of one stage holding layers ``[a, b)`` on a node with backend ``be``::

    peak = runtime[be]                                  fixed: Python + framework + allocator + context
         + (a == 0)    * embed[be]                      embedding table on stage 0
         + (b == L)    * (head[be] + head_act)          final norm + lm_head (+ logits buffers) on the last stage
         + (b - a)     * (layer[be] + layer_overhead)   weights + LoRA (fp32 w/grad/AdamW) + checkpointed activations

Allocation: each node's *capacity in layers* is
``(budget - runtime - embed/head if it sits at an end) / (layer + layer_overhead)``
and layers are handed out proportionally to capacity (largest remainder, at
least one layer each). Proportional to capacity means every node ends up using
the same fraction of its usable memory, so no node is the obvious OOM victim.
Stage 0 and the last stage pay for the embedding / lm_head first, so they get
fewer layers than their raw budget alone would suggest.

The numbers of the ``qwen3.8-27b`` preset come from files in this repo:

* MLX 4-bit (``mlx-community/Qwen3.8-27B-4bit``), ``split-lora fetch --dry-run``
  (``tests/results/fetch_dryrun_qwen38_27b.json``): layers 21:42 = 4.498 GB -> 0.2142 GB
  per layer (0.1995 GiB); 0:21 = 5.213 GB -> embedding 0.715 GB (0.666 GiB); 0:32 =
  7.566 GB checks out (32 x 0.2142 + 0.715). lm_head (untied, same shape, also 4-bit)
  is assumed to equal the embedding.
* CUDA NF4 (``Qwen/Qwen3.8-27B`` bf16 on disk, NF4 in VRAM): dry-run 42:64 = 19.275 GB and
  32:64 = 26.896 GB -> 0.7621 GB per bf16 layer on disk, lm_head 2.508 GB on disk (2.336
  GiB in fp16 VRAM; bitsandbytes leaves it unquantized). Live Kaggle run, layers 32:64 +
  head: 4.93 + 5.66 GiB of weights -> (10.59 - 2.336) / 32 = 0.258 GiB per NF4 layer.
* Overheads calibrated on the live 2-node run (``spikes/option-c-split-lora/results/
  qwen27b_e2e_summary.md``): the Mac held embed + 32 layers in 7.05 GiB of weights and
  peaked at 9.10 GiB (T=128, ``mx.checkpoint``) -> 0.015 GiB per layer (LoRA r=16: 0.48 M
  params x 16 B ~ 0.007 GiB, plus checkpointed inputs) and ~1.6 GiB fixed. The two T4s
  peaked at 6.26 + 7.44 = 13.70 GiB with 10.59 GiB of weights -> ~2.0 GiB fixed (two CUDA
  contexts) + 0.6 GiB of logits buffers on the head stage (B*T*V*10 bytes at T=256).

These are estimates for B=1, T<=256, LoRA r=16. Longer sequences need more headroom.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

BACKENDS = ("mlx", "cuda")
_BACKEND_ALIASES = {"mlx": "mlx", "metal": "mlx", "apple": "mlx", "mac": "mlx", "cuda": "cuda", "torch": "cuda", "gpu": "cuda", "nf4": "cuda", "cpu": "cuda"}


class PlanError(ValueError):
    """The nodes cannot hold the model (or the input is malformed). ``plan`` is set when it is an OOM."""

    def __init__(self, msg: str, plan: "Plan | None" = None):
        super().__init__(msg)
        self.plan = plan


def normalize_backend(be: str) -> str:
    try:
        return _BACKEND_ALIASES[be.strip().lower()]
    except KeyError:
        raise PlanError(f"unknown backend {be!r}; use mlx or cuda (aliases: torch, gpu, cpu)") from None


@dataclass(frozen=True)
class ModelSpec:
    """Memory cost model of one checkpoint family. GiB for memory, GB for downloads (see module docstring)."""

    name: str
    n_layers: int
    layer_gib: dict  # backend -> base weights per decoder layer in RAM/VRAM
    layer_overhead_gib: float  # per layer: LoRA weight+grad+AdamW (fp32) + checkpointed activations
    embed_gib: dict  # backend -> embedding table (stage 0 only)
    head_gib: dict  # backend -> final norm + lm_head (last stage only)
    head_act_gib: float  # logits buffers on the last stage
    runtime_gib: dict  # backend -> fixed per-node overhead
    layer_dl_gb: dict  # backend -> download per layer
    embed_dl_gb: dict
    head_dl_gb: dict
    repos: dict = field(default_factory=dict)  # backend -> checkpoint each backend loads
    toy: bool = False
    note: str = ""

    def per_layer_gib(self, be: str) -> float:
        return self.layer_gib[be] + self.layer_overhead_gib

    def fixed_gib(self, be: str, first: bool, last: bool) -> float:
        return self.runtime_gib[be] + (self.embed_gib[be] if first else 0.0) + (self.head_gib[be] + self.head_act_gib if last else 0.0)

    def peak_gib(self, be: str, a: int, b: int) -> float:
        return self.fixed_gib(be, a == 0, b == self.n_layers) + (b - a) * self.per_layer_gib(be)

    def download_gb(self, be: str, a: int, b: int) -> float:
        return (b - a) * self.layer_dl_gb[be] + (self.embed_dl_gb[be] if a == 0 else 0.0) + (self.head_dl_gb[be] if b == self.n_layers else 0.0)

    def repo_for(self, be: str) -> str | None:
        return self.repos.get(normalize_backend(be))


QWEN38_27B = ModelSpec(
    name="qwen3.8-27b",
    n_layers=64,
    layer_gib={"mlx": 0.1995, "cuda": 0.258},
    layer_overhead_gib=0.015,
    embed_gib={"mlx": 0.666, "cuda": 2.336},
    head_gib={"mlx": 0.666, "cuda": 2.336},
    head_act_gib=0.6,
    runtime_gib={"mlx": 1.6, "cuda": 2.0},
    layer_dl_gb={"mlx": 0.2142, "cuda": 0.7621},
    embed_dl_gb={"mlx": 0.715, "cuda": 2.508},
    head_dl_gb={"mlx": 0.715, "cuda": 2.508},
    repos={"mlx": "mlx-community/Qwen3.8-27B-4bit", "cuda": "Qwen/Qwen3.8-27B"},
    note="Qwen3.8-27B: MLX 4-bit (Macs) / NF4 (CUDA); numbers from fetch dry-runs and the live 2-node run",
)

TOY = ModelSpec(
    name="toy",
    n_layers=6,
    layer_gib={"mlx": 0.001, "cuda": 0.001},
    layer_overhead_gib=0.001,
    embed_gib={"mlx": 0.001, "cuda": 0.001},
    head_gib={"mlx": 0.001, "cuda": 0.001},
    head_act_gib=0.001,
    runtime_gib={"mlx": 0.3, "cuda": 0.3},
    layer_dl_gb={"mlx": 0.0, "cuda": 0.0},
    embed_dl_gb={"mlx": 0.0, "cuda": 0.0},
    head_dl_gb={"mlx": 0.0, "cuda": 0.0},
    toy=True,
    note="deterministic toy model (split_lora/toy.py, 6 layers); weights are generated locally, nothing is downloaded",
)

def _small_qwen35(name: str, n_layers: int, cuda_repo: str, mlx_repo: str, dl: dict) -> ModelSpec:
    """Qwen3.5 small models: same hybrid family as the 27B. Download sizes are ``fetch --dry-run`` measurements of the two repos;
    in-memory sizes use the ratios the 27B preset got from its live run (NF4 on CUDA, 4-bit on MLX, bf16 embeddings)."""
    cuda_dl, mlx_dl = dl["cuda"], dl["mlx"]  # (per layer, embedding, head) in GB
    g_cuda, g_mlx, g_emb = 0.258 / 0.7621, 0.1995 / 0.2142, 0.666 / 0.715
    return ModelSpec(
        name=name, n_layers=n_layers,
        layer_gib={"mlx": mlx_dl[0] * g_mlx, "cuda": cuda_dl[0] * g_cuda}, layer_overhead_gib=0.01,
        embed_gib={"mlx": mlx_dl[1] * g_emb, "cuda": cuda_dl[1] * g_emb}, head_gib={"mlx": mlx_dl[2] * g_emb, "cuda": cuda_dl[2] * g_emb},
        head_act_gib=0.6, runtime_gib={"mlx": 1.6, "cuda": 2.0},
        layer_dl_gb={"mlx": mlx_dl[0], "cuda": cuda_dl[0]}, embed_dl_gb={"mlx": mlx_dl[1], "cuda": cuda_dl[1]}, head_dl_gb={"mlx": mlx_dl[2], "cuda": cuda_dl[2]},
        repos={"mlx": mlx_repo, "cuda": cuda_repo},
        note=f"{name}: MLX 4-bit (Macs) / NF4 (CUDA); download sizes from fetch dry-runs, memory scaled like the 27B preset (not measured live)",
    )


QWEN35_4B = _small_qwen35("qwen3.5-4b", 32, "Qwen/Qwen3.5-4B", "mlx-community/Qwen3.5-4B-4bit",
                          {"cuda": (0.2231, 1.271, 1.271), "mlx": (0.0628, 0.358, 0.358)})
QWEN35_2B = _small_qwen35("qwen3.5-2b", 24, "Qwen/Qwen3.5-2B", "mlx-community/Qwen3.5-2B-4bit",
                          {"cuda": (0.1144, 1.017, 1.017), "mlx": (0.0322, 0.286, 0.286)})

PRESETS: dict[str, ModelSpec] = {"qwen3.8-27b": QWEN38_27B, "qwen3.5-4b": QWEN35_4B, "qwen3.5-2b": QWEN35_2B, "toy": TOY}
_PRESET_ALIASES = {"qwen3.8-27b": "qwen3.8-27b", "qwen3.8-27b-4bit": "qwen3.8-27b", "qwen38-27b": "qwen3.8-27b", "27b": "qwen3.8-27b", "toy": "toy",
                   "4b": "qwen3.5-4b", "2b": "qwen3.5-2b"}


def _generic_from_config(name: str, cfg: dict) -> ModelSpec:
    """Rough estimate from a HF ``config.json``: 4.5 bits/param for projections, 2 bytes on disk for CUDA (bf16)."""
    tc = cfg.get("text_config", cfg)
    L = int(tc["num_hidden_layers"])
    d = int(tc["hidden_size"])
    f = int(tc.get("intermediate_size", 4 * d))
    v = int(tc.get("vocab_size", 32000))
    params = 4 * d * d + 3 * d * f
    q4 = params * 4.5 / 8
    emb_q4, emb_bf16 = v * d * 4.5 / 8, v * d * 2
    gib = 2**30
    return ModelSpec(
        name=name, n_layers=L,
        layer_gib={"mlx": q4 / gib, "cuda": q4 / gib}, layer_overhead_gib=max(0.005, 16 * 16 * 7 * (d + f) / gib),
        embed_gib={"mlx": emb_q4 / gib, "cuda": emb_bf16 / gib}, head_gib={"mlx": emb_q4 / gib, "cuda": emb_bf16 / gib},
        head_act_gib=256 * v * 10 / gib, runtime_gib={"mlx": 1.6, "cuda": 2.0},
        layer_dl_gb={"mlx": q4 / 1e9, "cuda": params * 2 / 1e9}, embed_dl_gb={"mlx": emb_q4 / 1e9, "cuda": emb_bf16 / 1e9},
        head_dl_gb={"mlx": emb_q4 / 1e9, "cuda": emb_bf16 / 1e9}, repos={"mlx": name, "cuda": name},
        note=f"generic estimate from config.json of {name} (4.5 bits/param in memory)",
    )


def preset_for(model: str | None) -> ModelSpec | None:
    """The preset a name or repo id refers to, or None (no fallback)."""
    if not model:
        return None
    key = model.strip().lower()
    if key in _PRESET_ALIASES:
        return PRESETS[_PRESET_ALIASES[key]]
    last = key.rstrip("/").split("/")[-1]
    for name, spec in PRESETS.items():  # mlx-community/Qwen3.8-27B-4bit, Qwen/Qwen3.5-4B, ...
        if not spec.toy and name in last:
            return spec
    return None


def resolve_model_spec(model: str | None, toy: bool = False, warn=None) -> ModelSpec:
    """Preset name, a repo id that names a preset (e.g. ``mlx-community/Qwen3.8-27B-4bit``), a local dir
    with ``config.json`` (generic estimate). Anything else is an error: guessing another model's layer count gives a wrong cut."""
    if toy:
        return TOY
    if not model:
        return QWEN38_27B
    preset = preset_for(model)
    if preset is not None:
        return preset
    p = Path(model).expanduser()
    if (p / "config.json").is_file():
        cfg = json.loads((p / "config.json").read_text())
        meta = p / "split_lora_fetch.json"
        repo = json.loads(meta.read_text()).get("repo", "") if meta.is_file() else ""
        known = preset_for(repo)
        return known if known is not None else _generic_from_config(str(p), cfg)
    raise PlanError(f"no memory numbers for model {model!r}. Presets: {', '.join(n for n, s in PRESETS.items() if not s.toy)} "
                    "(or a local dir with config.json from `split-lora fetch`, which gets a generic estimate)")


# --------------------------------------------------------------------------- nodes
@dataclass
class NodeSpec:
    name: str
    mem_gb: float  # GiB donated to the job
    backend: str  # mlx | cuda
    url: str | None = None


_MEM_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*(g|gb|gib|gi)?\s*$", re.IGNORECASE)


def parse_mem(s: str | float | int) -> float:
    """``8`` / ``8G`` / ``8GB`` / ``8GiB`` / ``7.5g`` -> 8.0 (GiB)."""
    if isinstance(s, (int, float)):
        return float(s)
    m = _MEM_RE.match(str(s))
    if not m:
        raise PlanError(f"bad memory size {s!r}; use e.g. 8, 8G or 8GB")
    return float(m.group(1))


def parse_nodes(s: str, default_backend: str = "mlx") -> list[NodeSpec]:
    """``"smoke:8G:mlx,mauro:8G:mlx,kaggle:24G:cuda"`` -> nodes in chain order (backend optional)."""
    out = []
    for i, part in enumerate(x.strip() for x in s.split(",") if x.strip()):
        bits = part.split(":")
        if len(bits) == 1:
            name, mem, be = f"node{i}", bits[0], default_backend
        elif len(bits) == 2:
            name, mem, be = bits[0], bits[1], default_backend
        elif len(bits) == 3:
            name, mem, be = bits
        else:
            raise PlanError(f"bad node {part!r}; expected name:mem[:backend], e.g. mauro:8G:mlx")
        out.append(NodeSpec(name.strip() or f"node{i}", parse_mem(mem), normalize_backend(be)))
    if not out:
        raise PlanError("no nodes given")
    return out


# --------------------------------------------------------------------------- plan
@dataclass
class StagePlan:
    stage: int
    node: str
    backend: str
    mem_budget_gb: float
    layers: tuple[int, int]
    est_download_gb: float
    est_peak_gb: float
    fits: bool
    url: str | None = None

    @property
    def n_layers(self) -> int:
        return self.layers[1] - self.layers[0]

    @property
    def layers_str(self) -> str:
        return f"{self.layers[0]}:{self.layers[1]}"

    @property
    def missing_gb(self) -> float:
        return max(0.0, self.est_peak_gb - self.mem_budget_gb)


@dataclass
class Plan:
    model: str
    n_layers: int
    stages: list[StagePlan]
    note: str = ""

    @property
    def fits(self) -> bool:
        return all(s.fits for s in self.stages)

    @property
    def missing_gb(self) -> float:
        return round(sum(s.missing_gb for s in self.stages), 2)

    @property
    def cuts(self) -> list[int]:
        return [s.layers[1] for s in self.stages[:-1]]

    def diagnostic(self) -> str:
        if self.fits:
            return "ok"
        lines = [f"OOM: {self.model} ({self.n_layers} layers) does not fit on these nodes; missing {self.missing_gb:.2f} GiB in total"]
        for s in self.stages:
            if not s.fits:
                lines.append(f"  - stage {s.stage} '{s.node}' ({s.backend}): layers {s.layers_str} need ~{s.est_peak_gb:.2f} GiB but only {s.mem_budget_gb:.2f} GiB is donated (missing {s.missing_gb:.2f} GiB)")
        lines.append("  fix: donate more memory, add a node, or use a smaller model")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "n_layers": self.n_layers,
            "fits": self.fits,
            "missing_gb": self.missing_gb,
            "cuts": self.cuts,
            "note": self.note,
            "stages": [{**asdict(s), "layers": list(s.layers), "missing_gb": round(s.missing_gb, 2)} for s in self.stages],
        }


def _apportion(caps: list[float], L: int) -> list[int]:
    """Largest-remainder split of ``L`` proportional to ``caps``; every entry >= 1; prefers not to exceed floor(cap)."""
    n = len(caps)
    pos = [max(c, 0.0) for c in caps]
    tot = sum(pos)
    ideal = [L * c / tot for c in pos] if tot > 0 else [L / n] * n
    cnt = [max(1, int(math.floor(x))) for x in ideal]
    room = [max(0, int(math.floor(c)) - k) for c, k in zip(caps, cnt)]

    def rem(i: int) -> float:
        return ideal[i] - cnt[i]

    while sum(cnt) < L:  # hand out the rest: nodes with room first, then by largest remainder
        i = max(range(n), key=lambda j: (room[j] > 0, rem(j), caps[j]))
        cnt[i] += 1
        room[i] = max(0, room[i] - 1)
    while sum(cnt) > L:  # min-1 rule overshot: take from whoever is furthest above its ideal share
        i = max((j for j in range(n) if cnt[j] > 1), key=lambda j: (-rem(j), cnt[j]))
        cnt[i] -= 1
    return cnt


def plan_slices(spec: ModelSpec, nodes: list[NodeSpec], cuts: list[int] | None = None) -> Plan:
    """Contiguous ``0:k1, k1:k2, ..., k_{n-1}:L`` proportional to each node's usable memory.

    Never raises on OOM: check ``plan.fits`` / ``plan.diagnostic()`` (or use :func:`plan_or_raise`).
    ``cuts`` forces the boundaries (e.g. ``[21, 42]`` to reuse slices fetched beforehand).
    """
    L, n = spec.n_layers, len(nodes)
    if n == 0:
        raise PlanError("no nodes given")
    if n > L:
        raise PlanError(f"{n} nodes but the model has only {L} layers; every node needs at least one layer")
    for nd in nodes:
        nd.backend = normalize_backend(nd.backend)
        if nd.mem_gb <= 0:
            raise PlanError(f"node {nd.name!r}: memory must be > 0 (got {nd.mem_gb})")
    if cuts:
        bounds = [0, *[int(c) for c in cuts], L]
        if len(bounds) != n + 1 or any(b <= a for a, b in zip(bounds, bounds[1:])):
            raise PlanError(f"--cuts {cuts} must be {n - 1} increasing layer indices strictly inside 0..{L}")
        counts = [b - a for a, b in zip(bounds, bounds[1:])]
    else:
        caps = []
        for i, nd in enumerate(nodes):
            fixed = spec.fixed_gib(nd.backend, i == 0, i == n - 1)
            caps.append((nd.mem_gb - fixed) / spec.per_layer_gib(nd.backend))
        counts = _apportion(caps, L)
    stages, a = [], 0
    for i, (nd, k) in enumerate(zip(nodes, counts)):
        b = a + k
        peak = spec.peak_gib(nd.backend, a, b)
        stages.append(StagePlan(
            stage=i, node=nd.name, backend=nd.backend, mem_budget_gb=round(nd.mem_gb, 2), layers=(a, b),
            est_download_gb=round(spec.download_gb(nd.backend, a, b), 3), est_peak_gb=round(peak, 2),
            fits=peak <= nd.mem_gb + 1e-9, url=nd.url,
        ))
        a = b
    assert a == L
    return Plan(spec.name, L, stages, spec.note)


def plan_or_raise(spec: ModelSpec, nodes: list[NodeSpec], cuts: list[int] | None = None) -> Plan:
    p = plan_slices(spec, nodes, cuts)
    if not p.fits:
        raise PlanError(p.diagnostic(), p)
    return p


def parse_cuts(s: str | None) -> list[int] | None:
    if not s:
        return None
    try:
        return [int(x) for x in s.split(",") if x.strip()]
    except ValueError:
        raise PlanError(f"--cuts must look like 21,42 (got {s!r})") from None
