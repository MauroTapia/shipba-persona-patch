"""split-lora command line: serve | train | fetch | generate | doctor."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import sys
import time

from . import __version__, protocol, toy

DEFAULT_PORT = 8788


def _log(obj: dict) -> None:
    print(json.dumps(obj, default=str), flush=True)


def _token(a: argparse.Namespace) -> str:
    tok = a.token or os.environ.get("SPLIT_LORA_TOKEN")
    if not tok:
        raise SystemExit("missing --token (or SPLIT_LORA_TOKEN). Make one: python -c \"import secrets;print(secrets.token_urlsafe(16))\"")
    return tok


def _add_model_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("model")
    g.add_argument("--layers", required=True, help="layer slice A:B owned by this stage (B exclusive), e.g. 0:21")
    g.add_argument("--backend", choices=("mlx", "torch"), default=None, help="default: mlx on Apple Silicon, else torch")
    src = g.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="local dir (from `split-lora fetch`) or HF repo id (auto-fetches only this slice)")
    src.add_argument("--toy", action="store_true", help="deterministic toy model (no download; for smoke tests)")
    g.add_argument("--toy-n-layers", type=int, default=6)
    g.add_argument("--toy-seed", type=int, default=1234)
    g.add_argument("--lora-r", type=int, default=None, help="default 16 (real) / 4 (toy)")
    g.add_argument("--lora-alpha", type=float, default=None, help="default 32 (real) / 8 (toy)")
    g.add_argument("--lr", type=float, default=None, help="default 2e-4 (real) / 1e-2 (toy); stage 0 sends its lr to the chain")
    g.add_argument("--no-grad-ckpt", action="store_true", help="disable per-layer activation checkpointing")
    g.add_argument("--device", default="auto", help="torch: cuda:0 | cpu | auto")
    g.add_argument("--dtype", default="auto", help="torch: float16 | bfloat16 | float32 | auto")
    g.add_argument("--quant", default="auto", choices=("auto", "nf4", "none"), help="torch: NF4 base weights on CUDA by default")
    g.add_argument("--wire", choices=tuple(protocol.WIRE_DTYPES), default="fp32", help="precision of H sent downstream (grads always fp32)")
    g.add_argument("--timeout", type=float, default=900.0, help="HTTP timeout per hop, seconds")
    g.add_argument("--retries", type=int, default=4)


def _build(a: argparse.Namespace):
    from .stages import build_segment, default_backend, parse_layers

    a.backend = a.backend or default_backend()
    layers = parse_layers(a.layers)
    cfg = toy.ToyConfig(n_layers=a.toy_n_layers, seed=a.toy_seed) if a.toy else None
    return build_segment(
        a.backend, layers, model=a.model, toy_cfg=cfg, lora_r=a.lora_r, lora_alpha=a.lora_alpha, lr=a.lr,
        grad_ckpt=not a.no_grad_ckpt, device=a.device, dtype=a.dtype, quant=a.quant,
    )


# --------------------------------------------------------------------------- serve
def cmd_serve(a: argparse.Namespace) -> None:
    from . import adapters
    from .node import StageNode
    from .transport import StageHTTPServer

    tok = _token(a)
    if a.stage < 1:
        raise SystemExit("serve runs stages >= 1; stage 0 is `split-lora train`/`generate`")
    if a.last and a.next_url:
        raise SystemExit("--last and --next-url are exclusive")
    t0 = time.time()
    seg = _build(a)
    if a.load_adapters:
        _log({"loaded": adapters.load_stage(seg, a.load_adapters, a.stage)})
    node = StageNode(seg, a.stage, next_url=a.next_url, token=tok, wire=a.wire, save_dir=a.save_dir, timeout=a.timeout, retries=a.retries)
    srv = StageHTTPServer(node, tok, a.host, a.port).start()
    info = {"listening": f"http://{a.host}:{srv.port}", "stage": a.stage, "role": "last" if node.is_last else "middle", "load_s": round(time.time() - t0, 1), **seg.info()}
    _log(info)
    if a.next_url:
        try:
            h = node.down.client.health()
            _log({"next_ok": h.get("ok"), "next_stage": h.get("stage"), "next_layers": h.get("layers")})
            if h.get("layers") and h["layers"][0] != seg.spec.b:
                print(f"WARNING: next stage starts at layer {h['layers'][0]} but this stage ends at {seg.spec.b}", file=sys.stderr)
        except Exception as exc:
            print(f"WARNING: next stage not reachable yet ({exc}); requests will retry", file=sys.stderr)
    tunnel = None
    if a.tunnel:
        from .tunnel import Tunnel

        tunnel = Tunnel(srv.port)
        url = tunnel.start()
        bar = "=" * 72
        print(f"\n{bar}\n  Stage {a.stage} public URL:  {url}\n  upstream uses:  --next-url {url} --token <same token>\n{bar}\n", flush=True)
        _log({"tunnel_url": url})
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        if tunnel:
            tunnel.stop()
        srv.stop()


# --------------------------------------------------------------------------- train
def cmd_train(a: argparse.Namespace) -> None:
    from .node import ChainHead
    from .stages import cosine_lr

    tok = _token(a)
    if a.stage != 0:
        raise SystemExit("train runs on stage 0 (--stage 0 --layers 0:K)")
    seg = _build(a)
    head = ChainHead(seg, a.next_url, tok, wire=a.wire, timeout=a.timeout, retries=a.retries)
    if a.load_adapters:
        _log({"loaded": head.load(a.load_adapters, remote=False)})
    chain = head.health()
    _log({"chain": _chain_summary(chain)})
    if a.toy:
        cfg = seg.cfg

        def batch(i: int):
            return toy.make_batch(cfg, a.batch, a.seq, i)

        held = [toy.make_batch(cfg, a.batch, a.seq, 10_000 + i) for i in range(2)]
    else:
        if not a.data:
            raise SystemExit("--data file.jsonl is required with --model (lines: {'prompt','completion'} or {'text'})")
        from .data import JsonlBatches, load_tokenizer
        from .stages import resolve_model

        tk = load_tokenizer(str(resolve_model(a.model, seg.spec.a, seg.spec.b, quiet=True)))
        batch = JsonlBatches(tk, a.data, a.batch, a.max_len, seed=a.seed)
        held = []
        if a.eval_data:
            ev = JsonlBatches(tk, a.eval_data, 1, a.max_len, seed=0)
            held = [ev(i) for i in range(len(ev))]
    base_lr = seg.opt.param_groups[0]["lr"] if getattr(seg, "opt", None) is not None else seg.lr
    if held:
        _log({"eval": "before", "loss": sum(head.eval_loss(x, y) for x, y in held) / len(held)})
    t_start = time.time()
    for s in range(a.steps):
        lr = cosine_lr(base_lr, s, a.steps, a.warmup) if a.schedule == "cosine" else base_lr
        for m in range(a.grad_accum):
            ids, labels = batch(s * a.grad_accum + m)
            st = head.train_micro(ids, labels, step=(m == a.grad_accum - 1), loss_scale=1.0 / a.grad_accum, lr=lr)
            _log({"step": s, "micro": m, "lr": lr, **{k: v for k, v in st.items() if k != "hops"}, "hops_ms": [h.get("server_ms") for h in st["hops"]]})
        if held and a.eval_every and (s + 1) % a.eval_every == 0:
            _log({"eval": s + 1, "loss": sum(head.eval_loss(x, y) for x, y in held) / len(held)})
    _log({"done_steps": a.steps, "opt_steps_stage0": head.opt_steps, "skipped_stage0": head.skipped, "seconds": round(time.time() - t_start, 1)})
    if held:
        _log({"eval": "after", "loss": sum(head.eval_loss(x, y) for x, y in held) / len(held)})
    if a.save_adapters:
        _log({"saved": head.save(a.save_adapters)})


def _chain_summary(h: dict) -> list:
    out = []
    while h:
        out.append({k: h.get(k) for k in ("stage", "role", "backend", "layers", "model", "ok", "error", "url")})
        h = h.get("next")
    return out


# --------------------------------------------------------------------------- generate
def cmd_generate(a: argparse.Namespace) -> None:
    from .node import ChainHead

    tok = _token(a)
    seg = _build(a)
    head = ChainHead(seg, a.next_url, tok, wire=a.wire, timeout=a.timeout, retries=a.retries)
    if a.load_adapters:
        _log({"loaded": head.load(a.load_adapters, remote=a.load_remote)})
    if a.toy:
        ids = [int(x) for x in a.prompt.split()]
        out = head.generate(ids, a.max_new_tokens, use_cache=not a.no_cache)
        _log({"prompt_ids": ids, "new_ids": out})
        return
    from .data import load_tokenizer
    from .stages import resolve_model

    tk = load_tokenizer(str(resolve_model(a.model, seg.spec.a, seg.spec.b, quiet=True)))
    eos = tuple(x for x in [tk.eos_token_id] if x is not None)
    t0 = time.time()
    out = head.generate(tk(a.prompt)["input_ids"], a.max_new_tokens, eos, use_cache=not a.no_cache)
    dt = time.time() - t0
    print(tk.decode(out, skip_special_tokens=True), flush=True)
    _log({"new_tokens": len(out), "seconds": round(dt, 2), "ms_per_token": round(1e3 * dt / max(1, len(out)), 1)})


# --------------------------------------------------------------------------- fetch
def cmd_fetch(a: argparse.Namespace) -> None:
    from . import fetch
    from .stages import parse_layers

    lay = parse_layers(a.layers) if a.layers else (0, None)
    src = fetch.Source(a.repo, revision=a.revision, endpoint=a.endpoint or "")
    if a.dry_run:
        p = fetch.plan(src, lay[0], lay[1])
        s = p.summary()
        s["GB_needed"] = round(s["bytes_needed"] / 1e9, 3)
        s["GB_total"] = round(s["bytes_total_tensors"] / 1e9, 3)
        _log(s)
        return
    out = a.out or str(fetch.default_dir(a.repo, lay[0], lay[1] if lay[1] is not None else fetch.hf_keys.num_layers(json.loads(src.get("config.json")))))
    _log(fetch.fetch(src, lay[0], lay[1], out, workers=a.workers))


# --------------------------------------------------------------------------- doctor
def cmd_doctor(a: argparse.Namespace) -> None:
    rep: dict = {"split_lora": __version__, "python": sys.version.split()[0], "platform": f"{platform.system()} {platform.machine()}"}
    if importlib.util.find_spec("mlx") is not None:
        try:
            import mlx.core as mx

            rep["mlx"] = {"version": getattr(mx, "__version__", "?"), "device": str(mx.default_device())}
            try:
                rep["mlx"]["metal"] = bool(mx.metal.is_available())
                if rep["mlx"]["metal"]:
                    info = mx.metal.device_info()
                    rep["mlx"]["max_recommended_working_set_GiB"] = round(info.get("max_recommended_working_set_size", 0) / 2**30, 2)
            except Exception:
                pass
        except Exception as exc:
            rep["mlx"] = {"error": repr(exc)}
    else:
        rep["mlx"] = None
    rep["mlx_lm"] = importlib.util.find_spec("mlx_lm") is not None
    if importlib.util.find_spec("torch") is not None:
        import torch

        rep["torch"] = {"version": torch.__version__, "cuda": torch.cuda.is_available()}
        if torch.cuda.is_available():
            rep["torch"]["gpus"] = [f"{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 2**30:.1f} GiB)" for i in range(torch.cuda.device_count())]
        rep["torch"]["mps"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    else:
        rep["torch"] = None
    for mod in ("transformers", "bitsandbytes", "safetensors"):
        rep[mod] = importlib.util.find_spec(mod) is not None
    rep["cloudflared"] = shutil.which("cloudflared")
    if not rep["cloudflared"]:
        from .tunnel import install_hint

        rep["cloudflared_install"] = install_hint()
    rep["HF_TOKEN_set"] = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    if a.next_url:
        from .transport import Client

        t0 = time.perf_counter()
        try:
            h = Client(a.next_url, _token(a), timeout=20, retries=0).health()
            rep["next"] = {"url": a.next_url, "ok": True, "rtt_ms": round((time.perf_counter() - t0) * 1e3, 1), "chain": _chain_summary(h)}
        except Exception as exc:
            rep["next"] = {"url": a.next_url, "ok": False, "error": str(exc)}
    print(json.dumps(rep, indent=1, default=str))
    if a.next_url and not rep["next"]["ok"]:
        raise SystemExit(1)


# --------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="split-lora", description="Train one LoRA across machines that each hold a slice of layers.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run stage N >= 1: middle relay (with --next-url) or last stage (loss + backward)")
    s.add_argument("--stage", type=int, required=True)
    s.add_argument("--next-url", default=None)
    s.add_argument("--last", action="store_true", help="assert this is the last stage (no --next-url)")
    s.add_argument("--token", default=None)
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=DEFAULT_PORT)
    s.add_argument("--tunnel", action="store_true", help="also open a cloudflared quick tunnel and print its URL")
    s.add_argument("--load-adapters", default=None, help="dir with stageN_lora.safetensors to start from")
    s.add_argument("--save-dir", default="adapters", help="where this stage saves when stage 0 asks (default ./adapters)")
    _add_model_args(s)
    s.set_defaults(fn=cmd_serve)

    t = sub.add_parser("train", help="stage 0: data + embedding + layers 0:K, drives the chain")
    t.add_argument("--stage", type=int, default=0)
    t.add_argument("--next-url", required=True)
    t.add_argument("--token", default=None)
    t.add_argument("--steps", type=int, default=20)
    t.add_argument("--grad-accum", type=int, default=1)
    t.add_argument("--batch", type=int, default=1)
    t.add_argument("--seq", type=int, default=16, help="toy only: sequence length")
    t.add_argument("--max-len", type=int, default=256, help="max tokens per example (real model)")
    t.add_argument("--data", default=None, help="train JSONL")
    t.add_argument("--eval-data", default=None, help="held-out JSONL (loss before/after)")
    t.add_argument("--eval-every", type=int, default=0)
    t.add_argument("--schedule", choices=("constant", "cosine"), default="constant")
    t.add_argument("--warmup", type=int, default=0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--save-adapters", default=None, help="at the end, every stage saves its slice (stage 0 here, others in their --save-dir)")
    t.add_argument("--load-adapters", default=None)
    _add_model_args(t)
    t.set_defaults(fn=cmd_train)

    g = sub.add_parser("generate", help="greedy split inference across the chain (KV cache per hop)")
    g.add_argument("--stage", type=int, default=0)
    g.add_argument("--next-url", required=True)
    g.add_argument("--token", default=None)
    g.add_argument("--prompt", required=True, help="text (real model) or space-separated ids (toy)")
    g.add_argument("--max-new-tokens", type=int, default=64)
    g.add_argument("--no-cache", action="store_true", help="recompute the full sequence each token (slow, for checking)")
    g.add_argument("--load-adapters", default=None, help="stage-0 adapter dir")
    g.add_argument("--load-remote", action="store_true", help="also ask downstream stages to load from their --save-dir")
    _add_model_args(g)
    g.set_defaults(fn=cmd_generate)

    f = sub.add_parser("fetch", help="download only the tensors for a layer slice (HTTP Range)")
    f.add_argument("--repo", required=True)
    f.add_argument("--layers", default=None, help="A:B (default: all)")
    f.add_argument("--out", default=None)
    f.add_argument("--revision", default="main")
    f.add_argument("--endpoint", default=None, help="default $HF_ENDPOINT or https://huggingface.co")
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--dry-run", action="store_true", help="only read headers; print bytes needed vs total")
    f.set_defaults(fn=cmd_fetch)

    d = sub.add_parser("doctor", help="backend availability and a /health ping of the next stage")
    d.add_argument("--next-url", default=None)
    d.add_argument("--token", default=None)
    d.set_defaults(fn=cmd_doctor)
    return p


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
