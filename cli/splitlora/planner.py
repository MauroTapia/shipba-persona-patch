"""Decide whether a model fits on one node, and if not, where to cut it.

Memory per stage comes from memory_calculator.py (the engine's own calculator), so the CLI
and the RFC numbers never disagree.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from . import engine

GiB = 2**30

# short name -> (calculator config name, Hugging Face repo)
HF_MODELS = {
    "qwen2.5-3b": ("Qwen2.5-3B", "Qwen/Qwen2.5-3B"),
    "qwen2.5-7b": ("Qwen2.5-7B", "Qwen/Qwen2.5-7B"),
    "llama-3.1-8b": ("Llama-3.1-8B", "meta-llama/Llama-3.1-8B"),
    "qwen2.5-14b": ("Qwen2.5-14B", "Qwen/Qwen2.5-14B"),
    "qwen2.5-32b": ("Qwen2.5-32B", "Qwen/Qwen2.5-32B"),
}

TOY_LAYERS = 6


@dataclass
class Stage:
    node_id: str
    start: int
    end: int
    need_gib: float
    usable_gib: float

    @property
    def fits(self) -> bool:
        return self.need_gib <= self.usable_gib


@dataclass
class Plan:
    model: str
    hf_repo: str | None
    n_layers: int
    quant: str
    single_node: dict[str, float] = field(default_factory=dict)  # node_id -> GiB needed alone
    stages: list[Stage] = field(default_factory=list)
    fits_single: str | None = None  # node_id that can hold it alone, if any
    note: str = ""

    @property
    def ok(self) -> bool:
        return bool(self.stages) and all(s.fits for s in self.stages)

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "hf_repo": self.hf_repo,
            "n_layers": self.n_layers,
            "quant": self.quant,
            "single_node": self.single_node,
            "fits_single": self.fits_single,
            "stages": [s.__dict__ for s in self.stages],
            "ok": self.ok,
            "note": self.note,
        }


def available_models() -> list[str]:
    return ["toy", *HF_MODELS]


def _toy_plan(nodes: list[dict]) -> Plan:
    plan = Plan("toy", None, TOY_LAYERS, "fp32", note="Modelo de juguete del motor: sirve para probar el cluster sin GPU.")
    for n in nodes:
        plan.single_node[n["id"]] = 0.1
    if len(nodes) >= 2:
        a, b = nodes[0], nodes[1]
        k = TOY_LAYERS // 2
        plan.stages = [Stage(a["id"], 0, k, 0.05, a["usable_gib"]), Stage(b["id"], k, TOY_LAYERS, 0.05, b["usable_gib"])]
    return plan


def make_plan(model: str, nodes: list[dict], quant: str = "bf16", r: int = 16, batch: int = 1, seq: int = 256, ckpt: bool = True) -> Plan:
    """nodes: [{'id', 'usable_gib', ...}] of nodes that accept training."""
    if model == "toy":
        return _toy_plan(nodes)
    if model not in HF_MODELS:
        raise ValueError(f"modelo desconocido: {model}. Disponibles: {', '.join(available_models())}")
    mc = engine.memory_calculator()
    cfg_name, repo = HF_MODELS[model]
    m = next(x for x in mc.MODELS if x.name == cfg_name)
    plan = Plan(model, repo, m.layers, quant)

    alone = mc.split_devices(m, [0, m.layers], quant, r, batch, seq, ckpt)[0].total / GiB
    for n in nodes:
        plan.single_node[n["id"]] = round(alone, 2)
    big = [n for n in nodes if n["usable_gib"] >= alone]
    if big:
        best = max(big, key=lambda n: n["usable_gib"])
        plan.fits_single = best["id"]
        plan.stages = [Stage(best["id"], 0, m.layers, round(alone, 2), best["usable_gib"])]
        plan.note = "Entra en un solo nodo: no hace falta partirlo."
        return plan

    # Two-way: try every ordered pair of nodes and every cut; keep the one with the lowest worst-case utilization.
    best_plan, best_score = None, None
    for a, b in itertools.permutations(nodes, 2):
        for k in range(1, m.layers):
            d0, d1 = mc.split_devices(m, [0, k, m.layers], quant, r, batch, seq, ckpt)
            need0, need1 = d0.total / GiB, d1.total / GiB
            score = max(need0 / a["usable_gib"], need1 / b["usable_gib"])
            if best_score is None or score < best_score:
                best_score = score
                best_plan = [Stage(a["id"], 0, k, round(need0, 2), a["usable_gib"]), Stage(b["id"], k, m.layers, round(need1, 2), b["usable_gib"])]
    if best_plan:
        plan.stages = best_plan
        plan.note = "No entra en ningún nodo solo; partido en dos, entra." if best_score <= 1 else "Ni partido en dos entra con estos nodos."
    else:
        plan.note = "Hace falta al menos otro nodo para partirlo."
    return plan
