"""Deterministic memory budget for LoRA training, single node vs 2-way vs 3-way layer split.

Everything here is arithmetic on published ``config.json`` values plus the
assumptions listed in ``ASSUMPTIONS``. No measurement, no allocator model.
Run it, paste the output; do not retype numbers by hand.

    python3 memory_calculator.py                       # markdown to stdout
    python3 memory_calculator.py --json budget.json    # + machine-readable

Units: memory in GiB (2**30 bytes). Wire payloads in MB (10**6 bytes).
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, dataclass

GiB = 2**30
MB = 10**6


@dataclass(frozen=True)
class ModelCfg:
    name: str
    hidden: int  # hidden_size
    inter: int  # intermediate_size
    layers: int  # num_hidden_layers
    heads: int  # num_attention_heads
    kv_heads: int  # num_key_value_heads
    vocab: int  # vocab_size
    tie: bool  # tie_word_embeddings
    qkv_bias: bool  # Qwen2 has bias on q/k/v; Llama has none
    published_params_b: float  # model card total, billions (sanity check only)
    source: str

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim


# Values from each repo's config.json on the Hugging Face Hub.
MODELS: tuple[ModelCfg, ...] = (
    ModelCfg("Qwen2.5-3B", 2048, 11008, 36, 16, 2, 151936, True, True, 3.09, "huggingface.co/Qwen/Qwen2.5-3B/blob/main/config.json"),
    ModelCfg("Qwen2.5-7B", 3584, 18944, 28, 28, 4, 152064, False, True, 7.61, "huggingface.co/Qwen/Qwen2.5-7B/blob/main/config.json"),
    ModelCfg("Llama-3.1-8B", 4096, 14336, 32, 32, 8, 128256, False, False, 8.03, "huggingface.co/meta-llama/Llama-3.1-8B/blob/main/config.json"),
    ModelCfg("Qwen2.5-14B", 5120, 13824, 48, 40, 8, 152064, False, True, 14.7, "huggingface.co/Qwen/Qwen2.5-14B/blob/main/config.json"),
    ModelCfg("Qwen2.5-32B", 5120, 27648, 64, 40, 8, 152064, False, True, 32.5, "huggingface.co/Qwen/Qwen2.5-32B/blob/main/config.json"),
)

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

CEILINGS_GIB = {"mac16": 12.0, "t4": 15.0}

QUANT_BITS = 4.5  # 4-bit codes + one fp16 scale and one fp16 bias/absmax per group of 64

ASSUMPTIONS = [
    "Base weights: bf16 = 2 bytes/param.",
    f"4-bit base: every projection matrix (q,k,v,o,gate,up,down) at {QUANT_BITS} bits/param "
    "= 4-bit codes + 32 bits of per-group metadata per 64 weights (MLX q4 group_size=64 with fp16 scale+bias; "
    "bitsandbytes NF4 without double-quant has the same 4 + 32/64). NF4 with double-quant is 4 + 8/64 + 32/(64*256) ≈ 4.127 bits; "
    "we use 4.5 to be conservative. Embedding, lm_head, norms and biases stay bf16 (bitsandbytes default). "
    "mlx_lm also quantizes embeddings, so this overstates the MLX 4-bit footprint.",
    "LoRA on all 7 projections of every decoder layer: " + ", ".join(LORA_TARGETS) + ". Params per module = r*(in+out).",
    "LoRA training state in fp32: weight 4 + grad 4 + AdamW m 4 + v 4 = 16 bytes per LoRA param. Base gets no grads and no optimizer state.",
    "Activations saved for backward per decoder layer, bf16, no gradient checkpointing: "
    "B*T*(6*D + 2*kv_dim + 4*F + 7*r) elements * 2 bytes + B*H*T*4 bytes (softmax logsumexp). "
    "The 6*D are: layer input, attn-norm output, q, attention output, residual after attention, mlp-norm output; "
    "2*kv_dim are k and v; 4*F are gate, up, silu(gate), silu(gate)*up; 7*r are the LoRA x@A^T intermediates. "
    "Assumes fused/memory-efficient attention (SDPA/flash, no T*T score matrix) and LoRA computed in bf16 (autocast). "
    "An eager T*T attention adds B*H*T*T*2 bytes per layer; an fp32 upcast of each LoRA input adds more. Neither is counted.",
    "With per-layer gradient checkpointing: each layer keeps only its input (B*T*D*2 bytes) plus one layer's full activations live during recompute.",
    "The stage holding lm_head keeps B*T*V logits as bf16 + an fp32 copy + an fp32 grad = 10 bytes per logit.",
    "Cut buffers: H_K and dL/dH_K held once in fp32 on each side of each cut (B*T*D*4*2 bytes).",
    "Fixed runtime overhead per device: 0.5 GiB (allocator, kernels, CUDA context / Metal). This is an assumption, not a measurement.",
    "Usable ceilings: Mac 16 GB unified memory = 12 GiB usable by Metal (ASSUMPTION: macOS caps the GPU working set below physical RAM; "
    "the default cap on a 16 GB machine is lower than 12 and is raised with `sudo sysctl iogpu.wired_limit_mb=12288`; "
    "check `mx.metal.device_info()` on the actual Mac). T4: 16 GB card, 15 GiB usable (nvidia-smi reports 15360 MiB).",
    "Embedding table sits on the first stage, final norm + lm_head on the last. Layers are contiguous blocks.",
]


# ----------------------------------------------------------------------------
# per-component counts
# ----------------------------------------------------------------------------


def proj_shapes(m: ModelCfg) -> dict[str, tuple[int, int]]:
    """(in, out) of each projection in one decoder layer."""
    d, f, kv = m.hidden, m.inter, m.kv_dim
    return {"q_proj": (d, d), "k_proj": (d, kv), "v_proj": (d, kv), "o_proj": (d, d), "gate_proj": (d, f), "up_proj": (d, f), "down_proj": (f, d)}


def layer_params(m: ModelCfg) -> dict[str, int]:
    mats = sum(i * o for i, o in proj_shapes(m).values())
    bias = (m.hidden + 2 * m.kv_dim) if m.qkv_bias else 0
    norms = 2 * m.hidden
    return {"matrices": mats, "bias_norm": bias + norms, "total": mats + bias + norms}


def model_params(m: ModelCfg) -> dict[str, int]:
    lp = layer_params(m)["total"]
    embed = m.vocab * m.hidden
    head = 0 if m.tie else m.vocab * m.hidden
    total = m.layers * lp + embed + head + m.hidden
    return {"per_layer": lp, "embed": embed, "lm_head": head, "final_norm": m.hidden, "total": total}


def lora_params_per_layer(m: ModelCfg, r: int) -> int:
    return sum(r * (i + o) for i, o in proj_shapes(m).values())


def layer_weight_bytes(m: ModelCfg, quant: str) -> float:
    lp = layer_params(m)
    if quant == "bf16":
        return lp["total"] * 2
    return lp["matrices"] * QUANT_BITS / 8 + lp["bias_norm"] * 2


def act_bytes_layer_full(m: ModelCfg, b: int, t: int, r: int) -> int:
    elems = b * t * (6 * m.hidden + 2 * m.kv_dim + 4 * m.inter + 7 * r)
    return elems * 2 + b * m.heads * t * 4


def act_bytes_layer_input(m: ModelCfg, b: int, t: int) -> int:
    return b * t * m.hidden * 2


# ----------------------------------------------------------------------------
# per-device budget
# ----------------------------------------------------------------------------


@dataclass
class Device:
    layers: tuple[int, int]  # [start, end)
    has_embed: bool
    has_head: bool
    weights: float
    lora_state: float
    activations: float
    logits: float
    cut_buffers: float
    overhead: float

    @property
    def total(self) -> float:
        return self.weights + self.lora_state + self.activations + self.logits + self.cut_buffers + self.overhead


OVERHEAD_BYTES = 0.5 * GiB


def device_budget(m: ModelCfg, start: int, end: int, has_embed: bool, has_head: bool, n_cuts: int, quant: str, r: int, b: int, t: int, ckpt: bool) -> Device:
    nl = end - start
    w = nl * layer_weight_bytes(m, quant)
    if has_embed:
        w += m.vocab * m.hidden * 2
    if has_head:
        w += m.hidden * 2 + (m.vocab * m.hidden * 2 if not m.tie or not has_embed else 0)
    lora = nl * lora_params_per_layer(m, r) * 16
    if nl == 0:
        act = 0
    elif ckpt:
        act = nl * act_bytes_layer_input(m, b, t) + act_bytes_layer_full(m, b, t, r)
    else:
        act = nl * act_bytes_layer_full(m, b, t, r)
    logits = b * t * m.vocab * 10 if has_head else 0
    cuts = n_cuts * b * t * m.hidden * 4 * 2
    return Device((start, end), has_embed, has_head, w, lora, act, logits, cuts, OVERHEAD_BYTES)


def split_devices(m: ModelCfg, bounds: list[int], quant: str, r: int, b: int, t: int, ckpt: bool) -> list[Device]:
    """bounds = [0, k1, (k2,) N]."""
    n = len(bounds) - 1
    out = []
    for i in range(n):
        cuts = (1 if i > 0 else 0) + (1 if i < n - 1 else 0)
        out.append(device_budget(m, bounds[i], bounds[i + 1], i == 0, i == n - 1, cuts, quant, r, b, t, ckpt))
    return out


def even_bounds(n_layers: int, n_dev: int) -> list[int]:
    q, rem = divmod(n_layers, n_dev)
    sizes = [q + (1 if i < rem else 0) for i in range(n_dev)]
    return [0] + list(itertools.accumulate(sizes))


def balanced_bounds(m: ModelCfg, n_dev: int, quant: str, r: int, b: int, t: int, ckpt: bool) -> list[int]:
    """Cut points that minimize the largest per-device total (exhaustive search)."""
    best, best_b = None, None
    for cuts in itertools.combinations(range(1, m.layers), n_dev - 1):
        bounds = [0, *cuts, m.layers]
        worst = max(d.total for d in split_devices(m, bounds, quant, r, b, t, ckpt))
        if best is None or worst < best:
            best, best_b = worst, bounds
    return best_b


def verdict(total_bytes: float, ceiling_gib: float) -> str:
    return "FITS" if total_bytes <= ceiling_gib * GiB else "OOM"


# ----------------------------------------------------------------------------
# wire + comm (comm times use ASSUMED link figures, labelled as such)
# ----------------------------------------------------------------------------

LINKS_ASSUMED = {
    # name: (effective bandwidth in bit/s, round-trip latency in seconds). ESTIMATES, not measured.
    "thunderbolt_bridge": (10e9, 0.0003),
    "gigabit_lan": (0.94e9, 0.0005),
    "wifi": (100e6, 0.005),
    "cloudflared": (20e6, 0.080),
}


def wire_bytes(b: int, t: int, d: int, wire: str) -> int:
    return b * t * d * (2 if wire == "fp16" else 4)


def comm_ms_per_step(b: int, t: int, d: int, wire: str, n_cuts: int, link: str) -> float:
    """Per optimizer step, one micro-batch: each cut = one HTTP round trip carrying H forward and dL/dH back."""
    bw, rtt = LINKS_ASSUMED[link]
    per_cut = rtt + 2 * wire_bytes(b, t, d, wire) * 8 / bw
    return n_cuts * per_cut * 1e3


# ----------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------


def compute(b: int = 1, t: int = 256, r_total: int = 16) -> dict:
    out = {
        "batch": b,
        "seq": t,
        "lora_r_for_totals": r_total,
        "ceilings_gib": CEILINGS_GIB,
        "assumptions": ASSUMPTIONS,
        "links_assumed": {k: {"bits_per_s": v[0], "rtt_s": v[1]} for k, v in LINKS_ASSUMED.items()},
        "models": [],
    }
    for m in MODELS:
        p = model_params(m)
        entry = {
            "config": asdict(m),
            "params": p,
            "params_b": p["total"] / 1e9,
            "published_b": m.published_params_b,
            "weights_gib": {
                "bf16": (m.layers * layer_weight_bytes(m, "bf16") + (p["embed"] + p["lm_head"] + p["final_norm"]) * 2) / GiB,
                "q4": (m.layers * layer_weight_bytes(m, "q4") + (p["embed"] + p["lm_head"] + p["final_norm"]) * 2) / GiB,
            },
            "lora": {
                str(r): {"params": m.layers * lora_params_per_layer(m, r), "state_gib": m.layers * lora_params_per_layer(m, r) * 16 / GiB} for r in (8, 16)
            },
            "act_per_layer_mib": {"full": act_bytes_layer_full(m, b, t, r_total) / 2**20, "ckpt_input_only": act_bytes_layer_input(m, b, t) / 2**20},
            "wire_mb_per_direction": {w: wire_bytes(b, t, m.hidden, w) / MB for w in ("fp16", "fp32")},
            "comm_ms_per_step_fp16_ESTIMATE": {
                link: {"2way": comm_ms_per_step(b, t, m.hidden, "fp16", 1, link), "3way": comm_ms_per_step(b, t, m.hidden, "fp16", 2, link)}
                for link in LINKS_ASSUMED
            },
            "scenarios": [],
        }
        for quant, ckpt, n_dev in itertools.product(("bf16", "q4"), (True, False), (1, 2, 3)):
            if n_dev == 1:
                plans = {"single": [0, m.layers]}
            else:
                plans = {"even": even_bounds(m.layers, n_dev), "balanced": balanced_bounds(m, n_dev, quant, r_total, b, t, ckpt)}
            for plan, bounds in plans.items():
                devs = split_devices(m, bounds, quant, r_total, b, t, ckpt)
                worst = max(d.total for d in devs)
                entry["scenarios"].append(
                    {
                        "quant": quant,
                        "grad_ckpt": ckpt,
                        "n_devices": n_dev,
                        "plan": plan,
                        "bounds": bounds,
                        "per_device_gib": [round(d.total / GiB, 3) for d in devs],
                        "per_device_breakdown_gib": [
                            {
                                k: round(v / GiB, 3)
                                for k, v in (
                                    ("weights", d.weights),
                                    ("lora_state", d.lora_state),
                                    ("activations", d.activations),
                                    ("logits", d.logits),
                                    ("cut_buffers", d.cut_buffers),
                                    ("overhead", d.overhead),
                                )
                            }
                            for d in devs
                        ],
                        "max_device_gib": round(worst / GiB, 3),
                        "mac16": verdict(worst, CEILINGS_GIB["mac16"]),
                        "t4": verdict(worst, CEILINGS_GIB["t4"]),
                    }
                )
        out["models"].append(entry)
    return out


def _fmt_devs(s: dict) -> str:
    return " / ".join(f"{x:.2f}" for x in s["per_device_gib"])


def to_markdown(rep: dict) -> str:
    b, t, r = rep["batch"], rep["seq"], rep["lora_r_for_totals"]
    L = []
    L.append(f"# Memory budget (B={b}, T={t}, LoRA r={r} on all 7 projections, AdamW fp32)\n")
    L.append("Generated by `memory_calculator.py`. GiB = 2^30 bytes. Ceilings: Mac 16 GB → 12 GiB usable (assumption), T4 → 15 GiB.\n")
    L.append("## Model configs (config.json)\n")
    L.append("| Model | hidden | inter | layers | heads | kv | vocab | tied | params (calc) | params (card) |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for e in rep["models"]:
        c = e["config"]
        L.append(
            f"| {c['name']} | {c['hidden']} | {c['inter']} | {c['layers']} | {c['heads']} | {c['kv_heads']} | {c['vocab']} | {c['tie']} | {e['params_b']:.3f} B | {e['published_b']} B |"
        )
    L.append("\n## Weights and LoRA\n")
    L.append(
        "| Model | weights bf16 GiB | weights 4-bit GiB | LoRA r=8 params | r=8 state GiB | LoRA r=16 params | r=16 state GiB | act/layer full MiB | act/layer ckpt MiB |"
    )
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for e in rep["models"]:
        lo = e["lora"]
        L.append(
            f"| {e['config']['name']} | {e['weights_gib']['bf16']:.2f} | {e['weights_gib']['q4']:.2f} | {lo['8']['params']:,} | {lo['8']['state_gib']:.3f} | {lo['16']['params']:,} | {lo['16']['state_gib']:.3f} | {e['act_per_layer_mib']['full']:.1f} | {e['act_per_layer_mib']['ckpt_input_only']:.1f} |"
        )
    for ckpt in (True, False):
        L.append(
            f"\n## Per-device total, GiB, gradient checkpointing {'ON' if ckpt else 'OFF'} (worst device decides; balanced = cut points chosen to minimize the worst device)\n"
        )
        L.append("| Model | base | 1 node | Mac/T4 | 2-way even | 2-way balanced (bounds) | Mac/T4 | 3-way even | 3-way balanced (bounds) | Mac/T4 |")
        L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for e in rep["models"]:
            for quant in ("bf16", "q4"):
                sc = {(s["n_devices"], s["plan"]): s for s in e["scenarios"] if s["quant"] == quant and s["grad_ckpt"] == ckpt}
                s1, e2, b2, e3, b3 = sc[(1, "single")], sc[(2, "even")], sc[(2, "balanced")], sc[(3, "even")], sc[(3, "balanced")]
                L.append(
                    f"| {e['config']['name']} | {quant} | {s1['max_device_gib']:.2f} | {s1['mac16']}/{s1['t4']} | {_fmt_devs(e2)} | {_fmt_devs(b2)} ({b2['bounds']}) | {b2['mac16']}/{b2['t4']} | {_fmt_devs(e3)} | {_fmt_devs(b3)} ({b3['bounds']}) | {b3['mac16']}/{b3['t4']} |"
                )
    L.append(f"\n## Wire per cut, per direction (B={b}, T={t}) and comm time per step (fp16, ESTIMATES from assumed links)\n")
    links = list(rep["links_assumed"])
    L.append("| Model | D | fp16 MB | fp32 MB | " + " | ".join(f"{k} 2-way ms | {k} 3-way ms" for k in links) + " |")
    L.append("| --- | --- | --- | --- | " + " | ".join("--- | ---" for _ in links) + " |")
    for e in rep["models"]:
        c = e["comm_ms_per_step_fp16_ESTIMATE"]
        L.append(
            f"| {e['config']['name']} | {e['config']['hidden']} | {e['wire_mb_per_direction']['fp16']:.3f} | {e['wire_mb_per_direction']['fp32']:.3f} | "
            + " | ".join(f"{c[k]['2way']:.1f} | {c[k]['3way']:.1f}" for k in links)
            + " |"
        )
    L.append(
        "\nAssumed links (NOT measured): "
        + "; ".join(f"{k}: {v['bits_per_s'] / 1e6:g} Mbit/s, RTT {v['rtt_s'] * 1e3:g} ms" for k, v in rep["links_assumed"].items())
        + "."
    )
    L.append("Comm per step = n_cuts × (RTT + 2 × bytes × 8 / bandwidth). One micro-batch, no overlap with compute.\n")
    L.append("## Assumptions\n")
    L.extend(f"- {a}" for a in rep["assumptions"])
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--lora-r", type=int, default=16, help="rank used for the per-device totals")
    p.add_argument("--json", default=None)
    p.add_argument("--md", default=None)
    a = p.parse_args(argv)
    rep = compute(a.batch, a.seq, a.lora_r)
    md = to_markdown(rep)
    print(md)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1)
    if a.md:
        with open(a.md, "w") as f:
            f.write(md)


if __name__ == "__main__":
    main()
