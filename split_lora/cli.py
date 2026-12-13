"""split-lora command line: serve | train | fetch | generate | doctor | agent | plan | pull."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import socket
import sys
import time

from . import __version__, protocol, runner, toy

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

    tok = _token(a)
    if a.stage != 0:
        raise SystemExit("train runs on stage 0 (--stage 0 --layers 0:K)")
    seg = _build(a)
    head = ChainHead(seg, a.next_url, tok, wire=a.wire, timeout=a.timeout, retries=a.retries)
    if a.load_adapters:
        _log({"loaded": head.load(a.load_adapters, remote=False)})
    chain = head.health()
    _log({"chain": _chain_summary(chain)})
    batch, held = runner.make_batches(seg, a.toy, a.model, a.data, a.eval_data, a.batch, a.seq, a.max_len, a.seed)
    runner.train_loop(head, batch, held, a.steps, a.grad_accum, runner.base_lr_of(seg), a.schedule, a.warmup, a.eval_every, emit=_log)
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
    r = runner.generate(head, seg, a.toy, a.model, a.prompt, a.max_new_tokens, use_cache=not a.no_cache)
    if a.toy:
        _log({"prompt_ids": r["prompt_ids"], "new_ids": r["new_ids"]})
        return
    print(r["text"], flush=True)
    _log({k: r[k] for k in ("new_tokens", "seconds", "ms_per_token")})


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



# --------------------------------------------------------------------------- agent
def _default_mem_backend() -> str:
    return "mlx" if platform.system() == "Darwin" else "cuda"


def cmd_agent(a: argparse.Namespace) -> None:
    from .agent import ResourceAgent, open_gadget
    from .ui import UI

    tok = _token(a)
    ui = UI(plain=a.plain)
    ag = ResourceAgent(a.name, a.max_mem, a.backend, tok, a.host, a.port, model_cache=a.model_cache, auto_approve=a.auto_approve, save_dir=a.save_dir).start()
    gadget = f"http://127.0.0.1:{ag.port}/ui"
    ui.table(f"split-lora agent · {a.name}", ["", ""], [
        ["Estado", "idle (standby, sin modelo cargado)"],
        ["Backend", a.backend],
        ["Memoria del equipo", f"{ag.hw_mem_gb} GiB" if ag.hw_mem_gb else "?"],
        ["Tope a donar", f"{a.max_mem:g} GiB"],
        ["Escucha en", f"http://{a.host}:{ag.port}  (peers: http://{socket.gethostname()}:{ag.port})"],
        ["Gadget", gadget],
        ["Aprobación", "automática (--auto-approve)" if a.auto_approve else "manual, desde el Gadget"],
    ], show_header=False)
    _log({"agent": a.name, "listening": f"http://{a.host}:{ag.port}", "gadget": gadget, "backend": a.backend, "max_mem_gb": a.max_mem, "hw_mem_gb": ag.hw_mem_gb, "auto_approve": a.auto_approve})
    if a.open_gadget:
        open_gadget(ag.port)
    tunnel = None
    if a.tunnel:
        from .tunnel import Tunnel

        tunnel = Tunnel(ag.port)
        url = tunnel.start()
        bar = "=" * 72
        print(f"\n{bar}\n  Agent {a.name} public URL:  {url}\n  coordinator uses:  split-lora pull --peers ...,{url} --token <same token>\n{bar}\n", flush=True)
        _log({"tunnel_url": url})
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        if tunnel:
            tunnel.stop()
        ag.stop()


# --------------------------------------------------------------------------- plan
def cmd_plan(a: argparse.Namespace) -> None:
    from . import planner
    from .pull import plan_table
    from .ui import UI

    ui = UI(plain=a.plain)
    try:
        spec = planner.resolve_model_spec(a.model, toy=a.toy)
        if a.nodes:
            nodes = planner.parse_nodes(a.nodes, default_backend=planner.normalize_backend(a.my_backend or "mlx"))
        elif a.peers:
            from .transport import Client

            if a.my_mem is None:
                raise SystemExit("--peers needs --my-mem (memory this machine donates as stage 0)")
            tok = _token(a)
            nodes = [planner.NodeSpec(a.my_name or socket.gethostname().split(".")[0], planner.parse_mem(a.my_mem), planner.normalize_backend(a.my_backend or _default_mem_backend()))]
            for url in [u.strip() for u in a.peers.split(",") if u.strip()]:
                info = Client(url, tok, timeout=10, retries=1).get_json("/agent/info")
                nodes.append(planner.NodeSpec(info.get("name") or url, float(info["max_mem_gb"]), planner.normalize_backend(info.get("backend", "mlx")), url))
        else:
            raise SystemExit("pass --nodes name:mem:backend,... or --peers URL,... (with --my-mem)")
        plan = planner.plan_slices(spec, nodes, planner.parse_cuts(a.cuts))
    except planner.PlanError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    if a.json:
        print(json.dumps(plan.to_dict(), indent=1))
    else:
        t = plan_table(ui, plan, f"split-lora plan · {plan.model}")
        if ui.rich:
            ui.console.print(t)
        else:
            print(t)
    if not plan.fits:
        print(plan.diagnostic(), file=sys.stderr)
        raise SystemExit(1)


# --------------------------------------------------------------------------- pull
def cmd_pull(a: argparse.Namespace) -> None:
    from . import planner
    from .pull import PullError, run_pull
    from .ui import UI

    tok = _token(a)
    ui = UI(plain=a.plain)
    if not a.toy and not a.train_data and not a.prompt:
        ui.line("[dim]Sin --train-data / --prompt / --toy: solo reparto y montaje de tramos.[/dim]")
    try:
        res = run_pull(
            [u.strip() for u in a.peers.split(",") if u.strip()], tok, planner.parse_mem(a.my_mem), a.my_backend or _default_mem_backend(),
            model=a.model, toy=a.toy, my_name=a.my_name, my_model_dir=a.my_model_dir, train_data=a.train_data, eval_data=a.eval_data,
            steps=a.steps, lr=a.lr, batch=a.batch, seq=a.seq, max_len=a.max_len, grad_accum=a.grad_accum, schedule=a.schedule, warmup=a.warmup,
            prompt=a.prompt, max_new_tokens=a.max_new_tokens, wire=a.wire, approve_timeout=a.approve_timeout, ready_timeout=a.ready_timeout,
            save_adapters=a.save_adapters, release_after=a.release_after, cuts=planner.parse_cuts(a.cuts), toy_n_layers=a.toy_n_layers,
            requested_mem=planner.parse_mem(a.request_mem) if a.request_mem else None, http_timeout=a.timeout, ui=ui,
        )
    except (PullError, planner.PlanError) as exc:
        ui.line(f"[bold red]pull abortado:[/bold red] {exc}")
        raise SystemExit(1) from None
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(res, f, indent=1, default=str)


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

    ag = sub.add_parser("agent", help="standby daemon that donates memory: accepts/caps/rejects resource pulls via a local Gadget UI")
    ag.add_argument("--name", default=socket.gethostname().split(".")[0])
    ag.add_argument("--port", type=int, default=DEFAULT_PORT)
    ag.add_argument("--host", default="0.0.0.0")
    ag.add_argument("--max-mem", type=float, default=8.0, help="max GiB this machine is willing to donate")
    ag.add_argument("--backend", choices=("mlx", "cuda", "torch", "cpu"), default="mlx" if platform.system() == "Darwin" else "cuda")
    ag.add_argument("--model-cache", default=None, help="dir with slices from `split-lora fetch` (reused if layers match; else fetched here)")
    ag.add_argument("--save-dir", default="adapters", help="where this stage saves adapters when stage 0 asks")
    ag.add_argument("--auto-approve", action="store_true", help="approve every pull with min(requested, --max-mem)")
    ag.add_argument("--open-gadget", action="store_true", help="macOS: open the Gadget in the browser")
    ag.add_argument("--tunnel", action="store_true", help="also open a cloudflared quick tunnel and print its URL")
    ag.add_argument("--token", default=None)
    ag.add_argument("--plain", action="store_true", help="no rich output")
    ag.set_defaults(fn=cmd_agent)

    pl = sub.add_parser("plan", help="memory-aware auto-slicer: which layers go to which node")
    pl.add_argument("--model", default="qwen3.8-27b", help="preset (qwen3.8-27b, toy), HF repo id or local dir")
    pl.add_argument("--toy", action="store_true", help="same as --model toy")
    pl.add_argument("--nodes", default=None, help='chain order, e.g. "smoke:8G:mlx,mauro:8G:mlx,kaggle:24G:cuda" (8, 8G, 8GB = GiB)')
    pl.add_argument("--peers", default=None, help="agent URLs; reads /agent/info of each (needs --my-mem)")
    pl.add_argument("--my-mem", default=None, help="GiB this machine (stage 0) donates, with --peers")
    pl.add_argument("--my-backend", default=None, help="mlx | cuda (default: mlx on macOS)")
    pl.add_argument("--my-name", default=None)
    pl.add_argument("--cuts", default=None, help="force boundaries, e.g. 21,42 (to reuse slices fetched beforehand)")
    pl.add_argument("--token", default=None)
    pl.add_argument("--json", action="store_true")
    pl.add_argument("--plain", action="store_true")
    pl.set_defaults(fn=cmd_plan)

    pu = sub.add_parser("pull", help="coordinator: request memory from agents, auto-slice, train + infer on the same cut")
    pu.add_argument("--peers", required=True, help="agent URLs in chain order, e.g. http://mauro-mac.local:8788,https://x.trycloudflare.com")
    pu.add_argument("--my-mem", required=True, help="GiB this machine (stage 0) donates")
    pu.add_argument("--my-backend", default=None, help="mlx | cuda (default: mlx on macOS)")
    pu.add_argument("--my-name", default=None)
    pu.add_argument("--model", default="qwen3.8-27b", help="preset (qwen3.8-27b) or HF repo / local dir")
    pu.add_argument("--toy", action="store_true", help="deterministic toy model (no download)")
    pu.add_argument("--toy-n-layers", type=int, default=6)
    pu.add_argument("--my-model-dir", default=None, help="local dir with this machine's slice (else fetched)")
    pu.add_argument("--train-data", default=None)
    pu.add_argument("--eval-data", default=None)
    pu.add_argument("--steps", type=int, default=10)
    pu.add_argument("--lr", type=float, default=None)
    pu.add_argument("--batch", type=int, default=1)
    pu.add_argument("--seq", type=int, default=16, help="toy only: sequence length")
    pu.add_argument("--max-len", type=int, default=256)
    pu.add_argument("--grad-accum", type=int, default=1)
    pu.add_argument("--schedule", choices=("constant", "cosine"), default="constant")
    pu.add_argument("--warmup", type=int, default=0)
    pu.add_argument("--prompt", default=None, help="after training, generate on the same cut")
    pu.add_argument("--max-new-tokens", type=int, default=16)
    pu.add_argument("--wire", choices=tuple(protocol.WIRE_DTYPES), default="fp32")
    pu.add_argument("--cuts", default=None, help="force boundaries, e.g. 21,42")
    pu.add_argument("--request-mem", default=None, help="GiB to request from each peer (default: what each one offers)")
    pu.add_argument("--approve-timeout", type=float, default=300.0)
    pu.add_argument("--ready-timeout", type=float, default=3600.0)
    pu.add_argument("--timeout", type=float, default=900.0, help="HTTP timeout per hop, seconds")
    pu.add_argument("--save-adapters", default=None)
    pu.add_argument("--release-after", action="store_true", help="release every peer's lease at the end")
    pu.add_argument("--json-out", default=None, help="write the result (plans, losses, generation) to this file")
    pu.add_argument("--token", default=None)
    pu.add_argument("--plain", action="store_true")
    pu.set_defaults(fn=cmd_pull)
    return p


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
