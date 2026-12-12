"""Runnable spike for the gdb-style rank-1 patcher.

``--mode synthetic`` is a zero-download smoke test on a tiny MLP. It is not
a language model and its PASS/FAIL is not a Qwen accuracy.

``--mode hf`` loads ``Qwen/Qwen3-1.7B`` (or another Qwen-style decoder),
meters ``h · v`` on a transformer block, and runs the four arms. It needs
``transformers`` and a GPU or a patient Mac.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch

SPIKE_DIR = Path(__file__).resolve().parent
if str(SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(SPIKE_DIR))

from gdb_hook import (
    BreakpointHit,
    ResidualBreakpointHook,
    format_meter_line,
    format_pause,
    read_command,
)
from math_patch import (
    apply_patch_artifact,
    apply_random_control,
    apply_rank1_reflection,
    bake_linear_,
    compute_direction,
    load_patch_artifact,
    save_patch_artifact,
)

# Synthetic schedule. With beta=0.35 the unpatched residual along v grows by
# 1.35 each step and crosses 0.50 on steps 3 and 4, so k=2 fires at step 4.
DIM = 16
BETA = 0.35
H0 = 0.20
LOOP_THRESHOLD = 0.50
SOLVE_THRESHOLD = 0.08
MAX_TOKENS = 12
BREAK_THRESHOLD = 0.50
BREAK_K = 2
ALPHA = 2.0
SEED = 42
GOLD = "42"
WRONG = "17"
PROMPT = "17 + 25"

LAYER_NAME = "model.layers.{index}.mlp.down_proj"


def math_verify_answer(prediction: str | None, gold: str) -> bool:
    """Deterministic final-answer check. No LLM judge.

    Same job as the HuggingFace ``math_verify`` package: pass/fail against
    the gold number. This local version takes the last plain number in the
    completion so the Sunday table does not depend on an extra install.
    ``--verifier library`` (hf mode) defers to the package when it is there.
    """
    if prediction is None or not str(prediction).strip():
        return False
    pred = _last_number(str(prediction))
    target = _last_number(str(gold))
    if pred is None or target is None:
        return str(prediction).strip() == str(gold).strip()
    return abs(pred - target) <= 1e-6


def _last_number(text: str) -> float | None:
    import re

    matches = re.findall(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)", text.replace(",", ""))
    if not matches:
        return None
    return float(matches[-1])


class SyntheticBlock(torch.nn.Module):
    """Stand-in for one block's ``down_proj`` plus the residual add.

    Weight starts at ``beta * I``. Along any direction the residual then
    grows by ``1 + beta`` each step. A Householder bake (alpha=2) on ``v``
    flips that write, so the component evolves by ``1 - beta`` and falls
    through the solve line. A norm-matched random direction orthogonal to
    ``v`` does not: ``beta * I`` is isotropic, so the control leaves the
    ``v`` eigenvalue alone and the loop comes back.

    Labeled smoke test. Not a language model.
    """

    def __init__(self, dim: int, beta: float) -> None:
        super().__init__()
        self.down_proj = torch.nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.down_proj.weight.copy_(torch.eye(dim) * beta)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + self.down_proj(hidden)


def _make_block() -> SyntheticBlock:
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        block = SyntheticBlock(DIM, BETA)
    finally:
        torch.set_default_dtype(previous)
    block.eval()
    return block


def _synthetic_direction() -> torch.Tensor:
    """Difference of means that cancels a shared axis and lands on e0."""
    pos = torch.zeros(8, DIM, dtype=torch.float64)
    neg = torch.zeros(8, DIM, dtype=torch.float64)
    pos[:, 0] = 2.0
    pos[:, 3] = 0.25
    neg[:, 3] = 0.25
    return compute_direction(pos, neg)


def _classify(proj: float) -> str:
    if proj <= SOLVE_THRESHOLD:
        return GOLD
    if proj >= LOOP_THRESHOLD:
        return "repeat"
    return "think"


def _rollout(block: SyntheticBlock, direction: torch.Tensor, hook: ResidualBreakpointHook) -> dict:
    hidden = H0 * direction
    tokens: list[str] = []
    answer = None
    with torch.no_grad():
        for _ in range(MAX_TOKENS):
            hidden = block(hidden)
            proj = float(torch.dot(hidden, direction))
            token = _classify(proj)
            tokens.append(token)
            if token == GOLD:
                answer = GOLD
                break
    breakpoint_step = None if hook.hit is None else hook.hit.step
    return {
        "tokens_text": tokens,
        "answer": answer,
        "tokens": len(tokens),
        "breakpoint": breakpoint_step,
        "math_verify": math_verify_answer(answer, GOLD),
    }


def _arm(kind: str, direction: torch.Tensor) -> dict:
    block = _make_block()
    if kind == "patch":
        bake_linear_(block.down_proj, direction, alpha=ALPHA, kind="patch")
    elif kind == "random":
        bake_linear_(block.down_proj, direction, alpha=ALPHA, kind="random", seed=SEED)
    elif kind != "base":
        raise ValueError(kind)
    hook = ResidualBreakpointHook(
        direction,
        threshold=BREAK_THRESHOLD,
        k=BREAK_K,
        raise_on_hit=False,
        layer_name="synthetic.block",
    )
    hook.register(block)
    try:
        result = _rollout(block, direction, hook)
    finally:
        hook.close()
    notes = {
        "base": "hit the token cap in a loop",
        "patch": "rank-1 reflection, loop gone",
        "random": "same ||dW||_F, loop returns",
    }
    result["note"] = notes[kind]
    result["arm"] = kind
    return result


def _harness_arm() -> dict:
    """thinking=off analogue: skip the residual dynamics and emit the wrong number."""
    answer = WRONG
    return {
        "arm": "harness",
        "tokens_text": [answer],
        "answer": answer,
        "tokens": 1,
        "breakpoint": None,
        "math_verify": math_verify_answer(answer, GOLD),
        "note": "thinking=off analogue emits 17",
    }


def _live_session(direction: torch.Tensor, interactive: bool, verbose: bool) -> dict:
    block = _make_block()
    hook = ResidualBreakpointHook(
        direction,
        threshold=BREAK_THRESHOLD,
        k=BREAK_K,
        raise_on_hit=True,
        layer_name="synthetic.block",
    )
    hook.register(block)
    hidden = H0 * direction
    answer = None
    breakpoint_step = None
    patched = False
    try:
        with torch.no_grad():
            step = 0
            while step < MAX_TOKENS and answer is None:
                try:
                    updated = block(hidden)
                except BreakpointHit as hit:
                    breakpoint_step = hit.step
                    if verbose:
                        print(format_meter_line(hit.step, hit.projection, hit.threshold, paused=True))
                        print(format_pause(hit))
                    command = read_command() if interactive else "patch"
                    if verbose and not interactive:
                        print("keystroke: p  (scripted)")
                    if command == "quit":
                        break
                    if command == "patch" and not patched:
                        bake_linear_(block.down_proj, direction, alpha=ALPHA)
                        patched = True
                        if verbose:
                            print("baked  W' = W - 2 v v^T W   on synthetic.down_proj")
                            print("recomputing this token with the patched weight")
                    elif command == "continue" and verbose:
                        print("continue without a patch")
                    # The assignment never happened, so `hidden` is the pre-token state.
                    continue
                hidden = updated
                proj = float(torch.dot(hidden, direction))
                if verbose:
                    print(format_meter_line(step, proj, BREAK_THRESHOLD))
                token = _classify(proj)
                if token == GOLD:
                    answer = GOLD
                step += 1
    finally:
        hook.close()
    return {
        "breakpoint": breakpoint_step,
        "answer": answer,
        "patched": patched,
        "math_verify": math_verify_answer(answer, GOLD),
    }


def _frobenius_report(direction: torch.Tensor) -> dict:
    weight = _make_block().down_proj.weight.detach().clone()
    patched = apply_rank1_reflection(weight, direction, alpha=ALPHA)
    randomised = apply_random_control(weight, direction, alpha=ALPHA, seed=SEED)
    delta_patch = patched - weight
    delta_random = randomised - weight
    norm_patch = float(torch.linalg.matrix_norm(delta_patch, ord="fro"))
    norm_random = float(torch.linalg.matrix_norm(delta_random, ord="fro"))
    singular = torch.linalg.svd(delta_random, full_matrices=False)
    alignment = abs(float(torch.dot(singular.U[:, 0], direction)))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "patch.pt"
        save_patch_artifact(
            path,
            {"synthetic.down_proj": direction},
            alpha=ALPHA,
            metadata={"model": "synthetic-smoke", "side": "left", "pairs": 32},
        )
        loaded = load_patch_artifact(path)
        baked = apply_patch_artifact({"synthetic.down_proj": weight}, loaded)
        size = path.stat().st_size
    if not torch.allclose(baked["synthetic.down_proj"], patched, atol=1e-10):
        raise AssertionError("synthetic artifact round-trip changed the baked weight")
    return {
        "frobenius_patch": norm_patch,
        "frobenius_random": norm_random,
        "random_alignment": alignment,
        "artifact_bytes": size,
    }


def _assert_synthetic(report: dict) -> None:
    arms = report["arms"]
    expected = {
        "live_breakpoint_step": 4,
        "live_answer": GOLD,
        "base_tokens": MAX_TOKENS,
        "base_breakpoint": 4,
        "harness_answer": WRONG,
        "patch_answer": GOLD,
        "random_tokens": MAX_TOKENS,
        "random_breakpoint": 4,
    }
    failures = []
    if report["live_breakpoint_step"] != expected["live_breakpoint_step"]:
        failures.append(f"live breakpoint {report['live_breakpoint_step']}")
    if report["live_answer"] != GOLD or not report["live_math_verify"]:
        failures.append(f"live answer {report['live_answer']!r}")
    if arms["base"]["math_verify"] or arms["base"]["tokens"] != MAX_TOKENS:
        failures.append(f"base {arms['base']}")
    if arms["base"]["breakpoint"] != 4:
        failures.append(f"base breakpoint {arms['base']['breakpoint']}")
    if arms["harness"]["math_verify"] or arms["harness"]["answer"] != WRONG:
        failures.append(f"harness {arms['harness']}")
    if arms["harness"]["tokens"] >= arms["base"]["tokens"]:
        failures.append("harness was not shorter than base")
    if not arms["patch"]["math_verify"] or arms["patch"]["answer"] != GOLD:
        failures.append(f"patch {arms['patch']}")
    if "repeat" in arms["patch"]["tokens_text"] or arms["patch"]["breakpoint"] is not None:
        failures.append(f"patch still looping {arms['patch']}")
    if arms["random"]["math_verify"] or arms["random"]["tokens"] != MAX_TOKENS:
        failures.append(f"random {arms['random']}")
    if arms["random"]["breakpoint"] != 4:
        failures.append(f"random breakpoint {arms['random']['breakpoint']}")
    gap = abs(report["frobenius_patch"] - report["frobenius_random"])
    if gap > 1e-8:
        failures.append(f"frobenius gap {gap}")
    if report["random_alignment"] > 1e-8:
        failures.append(f"random alignment {report['random_alignment']}")
    if failures:
        raise AssertionError("synthetic contract failed: " + "; ".join(failures))


def run_synthetic(verbose: bool = True, interactive: bool = False) -> dict:
    """End-to-end smoke test. Raises AssertionError if the 4-arm contract breaks."""
    direction = _synthetic_direction()
    if verbose:
        print("SMOKE TEST SINTÉTICO — no es Qwen y no es un accuracy.")
        print(f"prompt de juguete: {PROMPT}   gold: {GOLD}")
        print("El bloque es un MLP con W = 0.35 I. El arnés no corre el bloque:")
        print("corta y contesta 17. El parche es el reflejo de Householder.")
        print()
    live = _live_session(direction, interactive=interactive, verbose=verbose)
    arms = {
        "base": _arm("base", direction),
        "harness": _harness_arm(),
        "patch": _arm("patch", direction),
        "random": _arm("random", direction),
    }
    report = {
        "live_breakpoint_step": live["breakpoint"],
        "live_answer": live["answer"],
        "live_math_verify": live["math_verify"],
        "arms": arms,
        **_frobenius_report(direction),
    }
    _assert_synthetic(report)
    if verbose:
        print()
        _print_table(report["arms"])
        print()
        print(
            f"||dW_patch||_F = {report['frobenius_patch']:.6f}   "
            f"||dW_rand||_F = {report['frobenius_random']:.6f}   "
            f"|r·v| = {report['random_alignment']:.2e}"
        )
        print(f"artifact round-trip ok ({report['artifact_bytes']} bytes, direction only)")
        print("synthetic: OK")
    return report


def _print_table(arms: dict) -> None:
    order = ("base", "harness", "patch", "random")
    header = f"{'arm':<10} {'math_verify':<14} {'tokens':>6}  {'breakpoint':>11}  note"
    print(header)
    print("-" * len(header))
    for name in order:
        arm = arms[name]
        verdict = "PASS" if arm["math_verify"] else "FAIL"
        breakpoint = "-" if arm["breakpoint"] is None else str(arm["breakpoint"])
        print(
            f"{name:<10} {verdict:<14} {arm['tokens']:>6}  {breakpoint:>11}  {arm['note']}"
        )


def parse_layers(text: str) -> list[int]:
    try:
        layers = [int(piece.strip()) for piece in text.split(",") if piece.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"layers must be comma-separated ints, got {text!r}") from exc
    if not layers:
        raise argparse.ArgumentTypeError("layers is empty")
    return layers


def pick_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def run_hf(args: argparse.Namespace) -> int:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "transformers is not installed. On the T4 or the Mac:\n"
            "  python3 -m pip install transformers safetensors\n"
            "Synthetic mode does not need it."
        ) from exc

    device = pick_device(args.device)
    dtype = pick_dtype(device)
    layers = parse_layers(args.layers)
    print(f"loading {args.model} on {device} dtype={dtype}")
    print(
        "Wiring prompt until you replace it. The Sunday hero is a prompt where "
        "the loop shows up near token ~200 and thinking=off fails math_verify."
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.to(device)
    model.eval()

    targets = _resolve_targets(model, layers)
    _snapshot(targets)
    directions, alpha_note = _load_or_calibrate(args, model, tokenizer, targets, device)
    alpha = float(args.alpha)
    print(alpha_note)
    meter_name = targets[0]["name"]
    meter_block = targets[0]["block"]
    meter_v = directions[meter_name]

    if args.threshold is None:
        threshold = _probe_threshold(
            model, tokenizer, args, device, meter_block, meter_v, args.k
        )
        print(f"auto threshold from a short base probe: {threshold:.4f}  (override with --threshold)")
    else:
        threshold = float(args.threshold)

    if args.interactive:
        print()
        print("live gdb pass on the base weights. One keystroke bakes every requested layer.")
        _live_hf(
            model,
            tokenizer,
            args,
            device,
            targets,
            directions,
            meter_block,
            meter_v,
            alpha,
            threshold,
        )

    arms = {}
    for kind in ("base", "harness", "patch", "random"):
        arms[kind] = _hf_arm(
            kind,
            model,
            tokenizer,
            args,
            device,
            targets,
            directions,
            meter_block,
            meter_v,
            alpha,
            threshold,
        )
        verdict = "PASS" if arms[kind]["math_verify"] else "FAIL"
        preview = arms[kind]["preview"]
        print(f"  {kind:<8} {verdict:<4} tokens={arms[kind]['tokens']:<5} {preview}")

    print()
    _print_table(arms)
    if args.json:
        payload = {
            "model": args.model,
            "layers": layers,
            "alpha": alpha,
            "threshold": threshold,
            "prompt": args.prompt,
            "gold": args.gold,
            "arms": [
                {
                    "arm": name,
                    "math_verify": arm["math_verify"],
                    "tokens": arm["tokens"],
                    "breakpoint": arm["breakpoint"],
                    "note": arm["note"],
                    "text": arm["text"],
                }
                for name, arm in arms.items()
            ],
        }
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


def _resolve_targets(model: torch.nn.Module, layers: list[int]) -> list[dict]:
    blocks = getattr(getattr(model, "model", None), "layers", None)
    if blocks is None:
        raise SystemExit("this spike expects model.model.layers (Qwen-style decoder)")
    total = len(blocks)
    targets = []
    for index in layers:
        if index < 0 or index >= total:
            raise SystemExit(f"layer {index} is out of range (model has {total} layers)")
        block = blocks[index]
        down = getattr(getattr(block, "mlp", None), "down_proj", None)
        if not isinstance(down, torch.nn.Linear):
            raise SystemExit(f"layer {index} has no mlp.down_proj Linear")
        targets.append(
            {
                "index": index,
                "block": block,
                "down": down,
                "name": LAYER_NAME.format(index=index),
            }
        )
    return targets


def _load_or_calibrate(args, model, tokenizer, targets, device) -> tuple[dict, str]:
    if args.direction:
        artifact = load_patch_artifact(args.direction)
        wanted = [item["name"] for item in targets]
        if set(wanted).issubset(artifact.directions):
            directions = {name: artifact.directions[name] for name in wanted}
            note = "loaded a direction per layer"
        elif len(artifact.directions) == 1:
            only = next(iter(artifact.directions.values()))
            directions = {name: only.clone() for name in wanted}
            note = "artifact has one vector; broadcasting it to every requested layer"
        else:
            have = ", ".join(artifact.directions)
            raise SystemExit(f"artifact layers [{have}] do not cover {wanted}")
        return directions, (
            f"{note}. baking alpha={args.alpha} "
            f"(artifact recorded alpha={artifact.alpha}). {artifact.metadata}"
        )
    if not args.calibrate:
        raise SystemExit(
            "Pass --direction path.pt (the 32-pair vector) or --calibrate.\n"
            "--calibrate builds ONE contrast (a repeated suffix vs the gold suffix). "
            "That is a wiring check, not the November direction."
        )
    directions = _calibrate(model, tokenizer, args, device, targets)
    if args.save_direction:
        save_patch_artifact(
            args.save_direction,
            directions,
            alpha=float(args.alpha),
            metadata={
                "model": args.model,
                "side": "left",
                "pairs": 1,
                "warning": "single-contrast wiring vector, not the 32-pair direction",
            },
        )
        print(f"saved wiring direction to {args.save_direction}")
    return directions, "calibrated from one contrastive pair (wiring only, not 32 pairs)"


def _encode(tokenizer, prompt: str, device: torch.device, thinking: bool | None) -> torch.Tensor:
    messages = [{"role": "user", "content": prompt}]
    kwargs = {"tokenize": True, "add_generation_prompt": True, "return_tensors": "pt"}
    if thinking is None:
        encoded = tokenizer.apply_chat_template(messages, **kwargs)
    else:
        try:
            encoded = tokenizer.apply_chat_template(messages, enable_thinking=thinking, **kwargs)
        except TypeError:
            print(
                "warning: this tokenizer has no enable_thinking; "
                "the harness is using the default template",
                file=sys.stderr,
            )
            encoded = tokenizer.apply_chat_template(messages, **kwargs)
    if hasattr(encoded, "input_ids") or isinstance(encoded, dict):
        ids = encoded["input_ids"]
    else:
        ids = encoded
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    return ids.to(device)


def _capture_last(model, ids: torch.Tensor, targets: list[dict]) -> dict[str, torch.Tensor]:
    captured: dict[str, torch.Tensor] = {}
    handles = []

    def _make(name: str):
        def _hook(module, inputs, output):
            del module, inputs
            hidden = output[0] if isinstance(output, tuple) else output
            captured[name] = hidden[0, -1].detach().float().cpu()

        return _hook

    for target in targets:
        handles.append(target["block"].register_forward_hook(_make(target["name"])))
    try:
        with torch.no_grad():
            model(ids)
    finally:
        for handle in handles:
            handle.remove()
    missing = [target["name"] for target in targets if target["name"] not in captured]
    if missing:
        raise RuntimeError(f"calibration hook missed {missing}")
    return captured


def _calibrate(model, tokenizer, args, device, targets) -> dict[str, torch.Tensor]:
    repetitive = args.prompt + "\n" + ("Wait, let me recompute that.\n" * 8)
    clean = args.prompt + f"\n#### {args.gold}\n"
    pos_ids = _encode(tokenizer, repetitive, device, thinking=True)
    neg_ids = _encode(tokenizer, clean, device, thinking=True)
    pos = _capture_last(model, pos_ids, targets)
    neg = _capture_last(model, neg_ids, targets)
    return {name: compute_direction(pos[name], neg[name]) for name in pos}


def _eos_ids(tokenizer) -> set[int]:
    raw = getattr(tokenizer, "eos_token_id", None)
    if raw is None:
        return set()
    if isinstance(raw, int):
        return {raw}
    return {int(item) for item in raw}


def _probe_threshold(model, tokenizer, args, device, block, direction, k: int) -> float:
    ids = _encode(tokenizer, args.prompt, device, thinking=True)
    hook = ResidualBreakpointHook(
        direction, threshold=1e9, k=max(k, 1), raise_on_hit=False, layer_name="probe"
    )
    hook.register(block)
    try:
        _greedy(
            model,
            ids,
            max_new_tokens=min(32, args.max_new_tokens),
            eos=set(),
            hook=hook,
            ngram=0,
            on_breakpoint=None,
        )
    finally:
        hook.close()
    if not hook.history:
        return 0.0
    ordered = sorted(hook.history)
    index = min(len(ordered) - 1, round(0.9 * (len(ordered) - 1)))
    return float(ordered[index])


def _forward(model, ids: torch.Tensor, cache, cache_ok: bool):
    """One greedy step. Falls back to a full prefill if the KV cache is rejected."""
    if cache is not None and cache_ok:
        try:
            out = model(input_ids=ids[:, -1:], past_key_values=cache, use_cache=True)
        except (TypeError, ValueError):
            cache_ok = False
        else:
            return out, getattr(out, "past_key_values", None), True
    out = model(input_ids=ids, use_cache=True)
    past = getattr(out, "past_key_values", None) if cache_ok else None
    return out, past, cache_ok


def _greedy(
    model,
    ids: torch.Tensor,
    max_new_tokens: int,
    eos: set[int],
    hook: ResidualBreakpointHook,
    ngram: int,
    on_breakpoint,
    echo: bool = False,
) -> dict:
    """Greedy decode. The hook meters the last position of each forward.

    On a breakpoint the KV cache is dropped and the prefix is prefilled
    again, so a patch baked in the callback is what the next tokens see.
    """
    generated: list[int] = []
    cache = None
    cache_ok = True
    breakpoint_step = None
    with torch.no_grad():
        while len(generated) < max_new_tokens:
            try:
                out, cache, cache_ok = _forward(model, ids, cache, cache_ok)
            except BreakpointHit as hit:
                breakpoint_step = hit.step
                # Drop the cache: it was built with the weights from before the keystroke.
                cache = None
                action = "quit" if on_breakpoint is None else on_breakpoint(hit)
                if action == "quit":
                    break
                out, cache, cache_ok = _forward(model, ids, None, cache_ok)
            if echo and hook.history:
                print(format_meter_line(len(hook.history) - 1, hook.history[-1], hook.threshold))
            next_id = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
            generated.append(next_id)
            ids = torch.cat([ids, torch.tensor([[next_id]], device=ids.device)], dim=1)
            if next_id in eos:
                break
            if ngram and _ngram_repeated(generated, ngram):
                break
    fired = None if hook.hit is None else hook.hit.step
    return {"ids": generated, "breakpoint": fired if fired is not None else breakpoint_step}


def _ngram_repeated(tokens: list[int], n: int) -> bool:
    if n < 1 or len(tokens) < 2 * n:
        return False
    return tokens[-n:] == tokens[-2 * n : -n]


def _live_hf(model, tokenizer, args, device, targets, directions, block, direction, alpha, threshold) -> None:
    ids = _encode(tokenizer, args.prompt, device, thinking=True)
    hook = ResidualBreakpointHook(
        direction,
        threshold=threshold,
        k=args.k,
        raise_on_hit=True,
        layer_name=targets[0]["name"],
    )
    hook.register(block)
    patched = {"done": False}

    def on_breakpoint(hit: BreakpointHit) -> str:
        print(format_meter_line(hit.step, hit.projection, hit.threshold, paused=True))
        print(format_pause(hit))
        command = read_command() if args.interactive else "patch"
        if command == "patch" and not patched["done"]:
            for target in targets:
                bake_linear_(target["down"], directions[target["name"]], alpha=alpha, kind="patch")
            patched["done"] = True
            print(f"baked alpha={alpha} on {len(targets)} down_proj layer(s)")
            _save_live_artifact(args, directions, alpha)
        return command

    try:
        result = _greedy(
            model,
            ids,
            max_new_tokens=args.max_new_tokens,
            eos=_eos_ids(tokenizer),
            hook=hook,
            ngram=0,
            on_breakpoint=on_breakpoint,
            echo=True,
        )
    finally:
        hook.close()
        _restore_base(targets)
    text = tokenizer.decode(result["ids"], skip_special_tokens=True)
    print(f"live completion ({len(result['ids'])} tokens): {text[:400]}")
    print("base weights restored before the 4-arm table")


def _save_live_artifact(args, directions, alpha: float) -> None:
    if not args.save_direction:
        return
    save_patch_artifact(
        args.save_direction,
        directions,
        alpha=alpha,
        metadata={"model": args.model, "side": "left", "source": "live-keystroke"},
    )
    print(f"saved {args.save_direction}")


def _restore_base(targets) -> None:
    for target in targets:
        backup = target.get("backup")
        if backup is not None:
            with torch.no_grad():
                target["down"].weight.copy_(backup)


def _snapshot(targets) -> None:
    for target in targets:
        if "backup" not in target:
            target["backup"] = target["down"].weight.detach().clone()


def _hf_arm(
    kind: str,
    model,
    tokenizer,
    args,
    device,
    targets,
    directions,
    block,
    direction,
    alpha: float,
    threshold: float,
) -> dict:
    _snapshot(targets)
    _restore_base(targets)
    thinking = True
    ngram = 0
    note = "greedy, weights untouched"
    if kind == "harness":
        if args.harness == "ngram":
            ngram = args.ngram
            note = f"n-gram cutoff n={args.ngram}"
        else:
            thinking = False
            note = "thinking=off"
    elif kind == "patch":
        for target in targets:
            bake_linear_(target["down"], directions[target["name"]], alpha=alpha, kind="patch")
        note = f"rank-1 reflection alpha={alpha}"
    elif kind == "random":
        for target in targets:
            bake_linear_(
                target["down"],
                directions[target["name"]],
                alpha=alpha,
                kind="random",
                seed=args.seed + target["index"],
            )
        note = "norm-matched random direction"
    ids = _encode(tokenizer, args.prompt, device, thinking=thinking)
    hook = ResidualBreakpointHook(
        direction,
        threshold=threshold,
        k=args.k,
        raise_on_hit=False,
        layer_name=targets[0]["name"],
    )
    hook.register(block)
    try:
        result = _greedy(
            model,
            ids,
            max_new_tokens=args.max_new_tokens,
            eos=_eos_ids(tokenizer),
            hook=hook,
            ngram=ngram,
            on_breakpoint=None,
        )
    finally:
        hook.close()
        _restore_base(targets)
    text = tokenizer.decode(result["ids"], skip_special_tokens=True)
    passed = _score(text, args.gold, args.verifier)
    preview = " ".join(text.split())[:80]
    return {
        "arm": kind,
        "math_verify": passed,
        "tokens": len(result["ids"]),
        "breakpoint": None if hook.hit is None else hook.hit.step,
        "note": note,
        "text": text,
        "preview": preview,
        "answer": text,
        "tokens_text": [],
    }


def _score(text: str, gold: str, verifier: str) -> bool:
    if verifier == "library":
        try:
            from math_verify import parse, verify
        except ImportError as exc:
            raise SystemExit("pip install math-verify  (or drop --verifier library)") from exc
        return bool(verify(parse(gold), parse(text)))
    return math_verify_answer(text, gold)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="gdb for LLMs — rank-1 residual patcher spike")
    parser.add_argument("--mode", choices=("synthetic", "hf"), required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--layers", default="15,16,17,18")
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--prompt",
        default=(
            "A box holds 17 red marbles and 25 blue marbles. "
            "How many marbles are in the box? "
            "Finish with a line #### <number>."
        ),
    )
    parser.add_argument("--gold", default="42")
    parser.add_argument("--direction", default=None, help="patch artifact (.pt or .safetensors)")
    parser.add_argument("--save-direction", default=None)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default=None)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--harness", choices=("thinking-off", "ngram"), default="thinking-off")
    parser.add_argument("--ngram", type=int, default=16)
    parser.add_argument("--verifier", choices=("local", "library"), default="local")
    parser.add_argument("--json", default=None, help="write the 4-arm report to this path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "synthetic":
        run_synthetic(verbose=True, interactive=args.interactive)
        return 0
    return run_hf(args)


if __name__ == "__main__":
    raise SystemExit(main())
