"""split-lora command line.

Three verbs for the resource-pull flow: ``setup`` (once per machine), ``share`` (give memory, approve
requests in this terminal) and ``pull`` (ask for it, train and generate). The rest: serve | train |
generate | status | nodes | agent | plan | runbook | rehearse | fetch | doctor.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

from . import __version__, config, protocol, runner, toy
from .ui import UI, flatten_chain, fmt_bytes, fmt_dur, sparkline, stage_label, where

DEFAULT_PORT = 8788


def _log(obj: dict) -> None:
    print(json.dumps(obj, default=str), flush=True)


def _token(a: argparse.Namespace) -> str:
    tok = a.token or os.environ.get("SPLIT_LORA_TOKEN") or config.load().get("token")
    if not tok:
        raise SystemExit("no token on this machine. Run `ayni setup` (first machine) or `ayni setup --token <the shared token>` (the others).")
    return tok


def _my_name(given: str | None) -> str:
    return given or config.load().get("name") or socket.gethostname().split(".")[0]


def _my_mem(given, backend: str) -> float:
    """GiB to donate: flag, else what `setup --mem` saved, else half of this machine's memory."""
    from . import planner
    from .agent import detect_hw_mem_gb

    v = given if given is not None else config.load().get("mem")
    if v is not None:
        return planner.parse_mem(str(v))
    hw = detect_hw_mem_gb(backend)
    if not hw:
        raise SystemExit("could not detect this machine's memory: pass the GiB to donate (--mem / --max-mem / --my-mem)")
    return float(max(1, int(hw / 2)))


def _add_common(p: argparse.ArgumentParser, next_url: str | None = "optional") -> None:
    p.add_argument("--token", default=None, help="shared secret (or env SPLIT_LORA_TOKEN)")
    p.add_argument("--log", choices=("auto", "pretty", "json"), default=None, help="output: pretty (TTY default) or json lines (pipes); env SPLIT_LORA_LOG")
    if next_url:
        p.add_argument("--next-url", default=os.environ.get("SPLIT_LORA_NEXT_URL"), help="URL of the next stage (or env SPLIT_LORA_NEXT_URL)")


def _need_next(a: argparse.Namespace) -> str:
    if not a.next_url:
        raise SystemExit("missing --next-url (or SPLIT_LORA_NEXT_URL): the URL of stage 1, e.g. http://mauro-mac.local:8788")
    return a.next_url


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--name", default=None, help="label for this machine in the demo output (default: hostname)")
    g = p.add_argument_group("model")
    g.add_argument("--layers", required=True, help="layer slice A:B owned by this stage (B exclusive), e.g. 0:21")
    g.add_argument("--backend", choices=("mlx", "torch"), default=None, help="default: mlx on Apple Silicon, else torch")
    src = g.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="local dir (from `ayni fetch`) or HF repo id (auto-fetches only this slice)")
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


# --------------------------------------------------------------------------- setup
def cmd_setup(a: argparse.Namespace) -> None:
    import secrets

    from . import planner

    cfg = config.load()
    made = not (a.token or cfg.get("token"))
    cfg["token"] = a.token or cfg.get("token") or secrets.token_urlsafe(16)
    cfg["name"] = a.name or cfg.get("name") or socket.gethostname().split(".")[0]
    if a.mem is not None:
        cfg["mem"] = planner.parse_mem(a.mem)
    where_ = config.save(cfg)
    ui = UI()
    ui.line(f"[bold]ayni setup[/bold] · {ui.esc(cfg['name'])}" + (f" · dona hasta {cfg['mem']:g} GiB" if cfg.get("mem") else ""))
    ui.line(f"  Guardado en {ui.esc(where_)} (solo lo lee tu usuario).")
    ui.line(("  Token nuevo. " if made else "  ") + "En cada una de las otras máquinas, una sola vez:")
    ui.line(f"    [cyan]ayni setup --token {ui.esc(cfg['token'])}[/cyan]")
    ui.line("  Pasalo por un canal privado: quien lo tiene puede pedirle memoria a estas máquinas.")
    ui.line("  Después:  [cyan]ayni share[/cyan] (dar memoria)   ·   [cyan]ayni pull <máquina> …[/cyan] (pedirla)")


# --------------------------------------------------------------------------- serve
def _lan_addresses(port: int) -> list[str]:
    out = []
    if platform.system() == "Darwin":
        try:
            name = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True, timeout=3).stdout.strip()
            if name:
                out.append(f"http://{name}.local:{port}")
        except Exception:
            pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # no packet is sent; picks the outbound interface
        out.append(f"http://{s.getsockname()[0]}:{port}")
        s.close()
    except Exception:
        pass
    return out


def cmd_serve(a: argparse.Namespace) -> None:
    from . import adapters
    from .node import StageNode
    from .transport import StageHTTPServer

    ui = UI(mode=a.log)
    tok = _token(a)
    if a.stage < 1:
        raise SystemExit("serve runs stages >= 1; stage 0 is `ayni train`/`generate`")
    if a.last and a.next_url:
        raise SystemExit("--last and --next-url are exclusive")
    name = a.name or platform.node().split(".")[0]
    t0 = time.time()
    ui.say(f"loading stage {a.stage} ({name}): layers {a.layers} …")
    seg = _build(a)
    if a.load_adapters:
        loaded = adapters.load_stage(seg, a.load_adapters, a.stage)
        ui.json({"loaded": loaded})
        ui.say(f"  loaded adapters from {loaded.get('path', a.load_adapters)}")
    node = StageNode(seg, a.stage, next_url=a.next_url, token=tok, wire=a.wire, save_dir=a.save_dir, timeout=a.timeout, retries=a.retries, name=name, on_event=ui.server_event)
    srv = StageHTTPServer(node, tok, a.host, a.port).start()
    info = {"listening": f"http://{a.host}:{srv.port}", "stage": a.stage, "name": name, "role": "last" if node.is_last else "middle", "load_s": round(time.time() - t0, 1), **seg.info()}
    ui.json(info)
    lay = info["layers"]
    ui.rule(f"stage {a.stage} · {name} · {where(info)} · layers {lay[0]}:{lay[1]} of {info.get('n_layers')} · {info['role']}")
    ui.say(f"  loaded in    {info['load_s']}s   lora r={info.get('lora_r')}  ({info.get('lora_params', 0):,} params)")
    lan = _lan_addresses(srv.port) if a.host in ("0.0.0.0", "") else [f"http://{a.host}:{srv.port}"]
    ui.say(f"  listening    {'   '.join(lan) or info['listening']}")
    if a.next_url:
        try:
            h = node.down.client.health()
            ui.json({"next_ok": h.get("ok"), "next_stage": h.get("stage"), "next_layers": h.get("layers")})
            ui.say(f"  next         {a.next_url}  →  stage {h.get('stage')} ({stage_label(h)}, {where(h)}, layers {h.get('layers')})  [green]ok[/green]")
            if h.get("layers") and h["layers"][0] != seg.spec.b:
                ui.warn(f"next stage starts at layer {h['layers'][0]} but this stage ends at {seg.spec.b}")
        except Exception as exc:
            ui.warn(f"next stage not reachable yet ({exc}); requests will retry")
    tunnel = None
    if a.tunnel:
        from .tunnel import Tunnel

        tunnel = Tunnel(srv.port)
        url = tunnel.start()
        bar = "=" * 72
        print(f"\n{bar}\n  Stage {a.stage} public URL:  {url}\n  upstream uses:  --next-url {url} --token <same token>\n{bar}\n", flush=True)
        ui.json({"tunnel_url": url})
    elif lan:
        ui.say(f"  upstream     --next-url {lan[0]}")
    ui.say(f"\n  waiting for stage {a.stage - 1} …  (Ctrl-C to stop)\n")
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
class _StopFlag:
    """First Ctrl-C: finish the current optimizer step on every stage, then eval/save. Second: abort."""

    def __init__(self, ui: UI):
        self.ui = ui
        self.set = False
        self.prev = None

    def __enter__(self):
        try:
            self.prev = signal.signal(signal.SIGINT, self._handle)
        except ValueError:  # not the main thread
            self.prev = None
        return self

    def _handle(self, *_):
        self.set = True
        signal.signal(signal.SIGINT, signal.default_int_handler)
        self.ui.warn("Ctrl-C: finishing this step on every stage, then eval + save (Ctrl-C again to abort)")

    def __exit__(self, *exc):
        if self.prev is not None:
            signal.signal(signal.SIGINT, self.prev)
        return False


def _demo_items(a: argparse.Namespace) -> list[dict]:
    items = [{"prompt": p} for p in (a.demo_prompt or [])]
    if a.demo_eval:
        if not a.eval_data:
            raise SystemExit("--demo-eval N takes its prompts from --eval-data")
        from .data import read_jsonl

        rows = [r for r in read_jsonl(a.eval_data) if "prompt" in r]
        items += [{"prompt": r["prompt"], "expected": r["completion"]} for r in rows[: a.demo_eval]]
    return items


def cmd_train(a: argparse.Namespace) -> None:
    from .node import ChainHead

    ui = UI(mode=a.log)
    tok = _token(a)
    if a.stage != 0:
        raise SystemExit("train runs on stage 0 (--stage 0 --layers 0:K)")
    next_url = _need_next(a)
    name = a.name or platform.node().split(".")[0]
    seg = _build(a)
    head = ChainHead(seg, next_url, tok, wire=a.wire, timeout=a.timeout, retries=a.retries)
    if a.load_adapters:
        ui.json({"loaded": head.load(a.load_adapters, remote=False)})
    chain = head.health()
    ui.json({"chain": _chain_summary(chain)})
    local = dict(seg.info(), stage=0, name=name)
    ui.chain(local, chain, next_url=next_url)
    hosts = [local, *flatten_chain(chain)]
    names = {h.get("stage", i): stage_label(h) for i, h in enumerate(hosts)}
    batch, held = runner.make_batches(seg, a.toy, a.model, a.data, a.eval_data, a.batch, a.seq, a.max_len, a.seed)
    demo = _demo_items(a)

    def gen(prompt: str) -> str:
        g = runner.generate(head, seg, a.toy, a.model, prompt, a.demo_max_new_tokens)
        return " ".join(map(str, g["new_ids"])) if a.toy else g["text"]

    if demo:
        ui.say(f"  generating 'before' for {len(demo)} prompt(s) across the chain …")
        for it in demo:
            it["before"] = gen(it["prompt"])
    base_lr = runner.base_lr_of(seg)
    ui.rule(f"training · {a.steps} steps × {a.grad_accum} micro-batches · lr {base_lr:g}" + (f" cosine (warmup {a.warmup})" if a.schedule == "cosine" else ""))
    losses: list[float] = []  # mean loss per optimizer step
    wire = {"up": 0, "down": 0}

    def emit(d: dict) -> None:
        if "eval" in d:
            ui.eval_line(d["eval"], d["loss"])
        else:
            ui.json(d)

    def on_step(s: int, micros: list[dict], lr: float) -> None:
        wire["up"] += sum(m["bytes_up"] for m in micros)
        wire["down"] += sum(m["bytes_down"] for m in micros)
        losses.append(ui.step_line(s, a.steps, micros, lr, names, losses[-1] if losses else None))
        if a.pace:
            time.sleep(a.pace)

    with _StopFlag(ui) as stop:
        tr = runner.train_loop(head, batch, held, a.steps, a.grad_accum, base_lr, a.schedule, a.warmup, a.eval_every, emit=emit, on_step=on_step, should_stop=lambda: stop.set)
    done, secs = tr["done_steps"], tr["seconds"]
    if demo:
        ui.say(f"  generating 'after' for {len(demo)} prompt(s) …")
        for it in demo:
            it["after"] = gen(it["prompt"])
        ui.before_after(demo)
    saved = None
    if a.save_adapters:
        saved = head.save(a.save_adapters)
        ui.json({"saved": saved})
    rows = [
        ("machines", "  →  ".join(f"{stage_label(h)} ({where(h)}, {h['layers'][0]}:{h['layers'][1]})" for h in hosts if h.get("layers"))),
        ("optimizer steps", f"{head.opt_steps} applied, {head.skipped} skipped" + (f"  (stopped early: {done}/{a.steps})" if done < a.steps else "")),
    ]
    if losses:
        rows.append(("train loss", f"{losses[0]:.4f} → {losses[-1]:.4f}   {sparkline(losses)}"))
    if tr["eval_before"] is not None and tr["eval_after"] is not None:
        rel = (tr["eval_after"] - tr["eval_before"]) / tr["eval_before"] * 100 if tr["eval_before"] else 0.0
        rows.append(("held-out loss", f"{tr['eval_before']:.4f} → {tr['eval_after']:.4f}  ({rel:+.0f}%)"))
    if demo and any(it.get("expected") is not None for it in demo):
        hits = sum(it["after"].strip() == it["expected"].strip() for it in demo if it.get("expected") is not None)
        n = sum(it.get("expected") is not None for it in demo)
        rows.append(("exact match (demo)", f"{hits}/{n}"))
    rows.append(("time", f"{fmt_dur(secs)}  ({secs / max(1, done):.1f} s/step)"))
    rows.append(("over the wire", f"↑ {fmt_bytes(wire['up'])}  ↓ {fmt_bytes(wire['down'])}   (activations up, gradients down; no weights)"))
    if saved:
        for st in saved["stages"]:
            rows.append((f"adapter stage {st.get('stage')}", f"{names.get(st.get('stage'), '?')}: {st.get('path')}  ({fmt_bytes(st.get('bytes', 0))})"))
    ui.summary(rows)


def _chain_summary(h: dict) -> list:
    out = []
    while h:
        out.append({k: h.get(k) for k in ("stage", "name", "role", "backend", "layers", "model", "ok", "error", "url")})
        h = h.get("next")
    return out


# --------------------------------------------------------------------------- generate
def cmd_generate(a: argparse.Namespace) -> None:
    from .node import ChainHead

    ui = UI(mode=a.log)
    tok = _token(a)
    seg = _build(a)
    head = ChainHead(seg, _need_next(a), tok, wire=a.wire, timeout=a.timeout, retries=a.retries)
    if a.load_adapters:
        ui.json({"loaded": head.load(a.load_adapters, remote=a.load_remote)})
    r = runner.generate(head, seg, a.toy, a.model, a.prompt, a.max_new_tokens, use_cache=not a.no_cache)
    if a.toy:
        ui.json({"prompt_ids": r["prompt_ids"], "new_ids": r["new_ids"]})
        ui.say(f"  {' '.join(map(str, r['prompt_ids']))} [green]{' '.join(map(str, r['new_ids']))}[/green]")
        return
    print(r["text"], flush=True)
    stats = {k: r[k] for k in ("new_tokens", "seconds", "ms_per_token")}
    ui.json(stats)
    ui.say(f"\n  [dim]{stats['new_tokens']} tokens in {stats['seconds']}s ({stats['ms_per_token']} ms/token across the chain)[/dim]")


# --------------------------------------------------------------------------- status
def cmd_status(a: argparse.Namespace) -> None:
    from .transport import Client

    ui = UI(mode=a.log)
    url = _need_next(a)
    client = Client(url, _token(a), timeout=20, retries=0)
    while True:
        t0 = time.perf_counter()
        try:
            chain = flatten_chain(client.health())
            rtt = (time.perf_counter() - t0) * 1e3
        except Exception as exc:
            chain, rtt = [{"ok": False, "url": url, "error": str(exc)}], None
        if a.watch and ui.pretty and sys.stdout.isatty():
            print("\x1b[H\x1b[2J", end="")
        ui.status_table(chain, url, rtt)
        if not a.watch:
            if not all(h.get("ok") for h in chain):
                raise SystemExit(1)
            return
        try:
            time.sleep(a.watch)
        except KeyboardInterrupt:
            return


# --------------------------------------------------------------------------- nodes
def _short_addr(url: str, width: int = 26) -> str:
    """Host of a peer for tables. Quick-tunnel names are four random words: the first ones identify it."""
    host = url.split("://", 1)[-1]
    if host.endswith(".trycloudflare.com"):
        host = host[: -len(".trycloudflare.com")]
        return host if len(host) <= width else host[: width - 1] + "…"
    return host


def cmd_nodes(a: argparse.Namespace) -> None:
    """Every machine in the pool: this one plus each peer running `share`. Peers given here are remembered for `pull`."""
    from .transport import Client

    ui = UI(plain=a.plain)
    cfg = config.load()
    if a.forget:
        cfg.pop("peers", None)
        config.save(cfg)
        ui.line("Lista de nodos borrada.")
        return
    given = [_peer_url(u) for u in a.peer]
    tok = _token(a)
    backend = _default_mem_backend()
    while True:
        peers, lost, reg_err = _group_peers(tok, given or cfg.get("peers") or [])
        if not peers and not lost:
            raise SystemExit("nobody in the group yet: on each machine that lends memory run `ayni share` (it shows up here by itself), "
                             "or name machines by hand: `ayni nodes mauro-mac.local`" + (f"\n({reg_err})" if reg_err else ""))
        me = {"name": _my_name(None), "url": None, "ok": True, "backend": backend, "max_mem_gb": _my_mem(None, backend), "state": "coordinador"}
        nodes = [me]
        for c in lost:  # announced, but none of its addresses answers from here
            nodes.append({"name": c.get("name"), "url": (c.get("urls") or ["?"])[0], "ok": False,
                          "error": "anunciada, pero no responde desde acá (¿otra red? que use `ayni share --tunnel`)"})
        for url in peers:
            t0 = time.perf_counter()
            try:
                info = Client(url, tok, timeout=10, retries=0).get_json("/agent/info")
                nodes.append({**info, "url": url, "ok": True, "rtt_ms": round((time.perf_counter() - t0) * 1e3, 1)})
            except Exception as exc:
                nodes.append({"name": None, "url": url, "ok": False, "error": str(exc).rsplit(": ", 1)[-1][:60]})
        if a.json:
            print(json.dumps({"nodes": nodes}, default=str), flush=True)
        else:
            if a.watch and sys.stdout.isatty():
                print("\x1b[H\x1b[2J", end="")
            rows = []
            for n in nodes:
                addr = _short_addr(n["url"]) if n["url"] else "esta máquina"
                if not n["ok"]:
                    err = f"[red]sin respuesta: {ui.esc(n['error'])}[/red]"
                    rows.append(["[red]●[/red]", ui.esc(n.get("name") or "?"), ui.esc(addr), "", "", err, "", ""])
                    continue
                ls = (n.get("lease") or {}) if n.get("state") != "idle" else {}  # an idle node keeps its last lease on record: not work
                lay = ls.get("assigned_layers")
                work = f"{ls.get('requester', '?')} · {lay[0]}:{lay[1]}" if lay else (str(ls.get("requester")) if ls.get("status") in ("pending", "approved") else "")
                rows.append(["[green]●[/green]", ui.esc(n["name"]), ui.esc(addr), n.get("backend", "?"), f"{n.get('max_mem_gb', 0):g} GiB", ui.esc(n.get("state", "?")),
                             ui.esc(work), f"{n['rtt_ms']:.0f} ms" if "rtt_ms" in n else ""])
            up = sum(n["ok"] for n in nodes)
            total = sum(float(n.get("max_mem_gb") or 0) for n in nodes if n["ok"])
            cols = ["", "Nodo", "Dirección", "Backend", "Ofrece", "Estado", "Para", "Ping"]
            if ui.rich and ui.console.width < 110:  # narrow terminal: the name identifies the node; keep the address only for one that did not answer
                for r, n in zip(rows, nodes):
                    if not n["ok"]:
                        r[1] = r[2]
                cols, rows = cols[:2] + cols[3:], [r[:2] + r[3:] for r in rows]
            ui.table(f"ayni nodes · {up} de {len(nodes)} conectados · {total:g} GiB en total", cols, rows)
            if reg_err:
                ui.line(f"[yellow]Registro del grupo no disponible ({ui.esc(reg_err)}): solo se ven las máquinas guardadas a mano.[/yellow]")
        if given and cfg.get("peers") != given:
            cfg["peers"] = given
            config.save(cfg)
            if not a.json:
                ui.line("[dim]Guardados en este orden: `ayni pull` sin máquinas les pide a estos nodos.[/dim]")
        if not a.watch:
            if not all(n["ok"] for n in nodes):
                raise SystemExit(1)
            return
        try:
            time.sleep(a.watch)
        except KeyboardInterrupt:
            return


def _group_peers(tok: str, saved: list[str]) -> tuple[list[str], list[dict], str]:
    """Peers to ask, in chain order: the ones saved by hand, then every machine announced in the group
    registry that answers on one of its addresses (ADR-006).

    Returns (urls, unreachable registry cards, registry error or "")."""
    from . import registry
    from .transport import Client

    cfg = config.load()
    endpoint = registry.url(cfg)
    if not endpoint:
        return list(saved), [], ""
    try:
        cards = registry.list_nodes(endpoint, tok)
    except registry.RegistryError as exc:
        return list(saved), [], str(exc)
    mine = cfg.get("node_id")
    out, lost = list(saved), []
    for c in cards:
        if c.get("id") == mine:
            continue
        urls = [u.rstrip("/") for u in c.get("urls") or []]
        if any(u in out for u in urls):
            continue
        for u in urls:
            try:
                Client(u, tok, timeout=4, retries=0).get_json("/agent/info")
                out.append(u)
                break
            except Exception:
                continue
        else:
            lost.append(c)
    return out, lost, ""


# --------------------------------------------------------------------------- agent
def _default_mem_backend() -> str:
    return "mlx" if platform.system() == "Darwin" else "cuda"


YES = ("s", "si", "sí", "y", "yes")
NO = ("n", "no")


def parse_approval(ans: str, top: float) -> float | bool | None:
    """Answer to "¿Aceptar?": GiB to give, ``False`` to reject, ``None`` to ask again.

    Only an explicit yes or a positive number gives memory. Enter, typos and anything else never do:
    a stray keystroke must not hand the machine to someone."""
    a = ans.strip().lower()
    if a in YES:
        return top
    if a in NO:
        return False
    m = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(?:gib|gb|g)?", a)
    if m:
        gb = float(m.group(1).replace(",", "."))
        return gb if gb > 0 else None
    return None


def _flush_stdin() -> None:
    """Drop keystrokes typed before the question (a stray Enter would otherwise answer it)."""
    try:
        import termios

        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    except Exception:
        pass


def _show_request(ls: dict, ui: UI) -> None:
    extra = []
    if ls.get("proposed_layers"):
        a, b = ls["proposed_layers"]
        extra.append(f"capas {a}:{b}")
    if ls.get("est_download_gb"):
        extra.append(f"baja ~{ls['est_download_gb']:g} GB a disco")
    if ls.get("est_peak_gb"):
        extra.append(f"pico estimado {ls['est_peak_gb']:g} GiB")
    ui.line(f"\n[bold yellow]Pedido de memoria[/bold yellow] · [bold]{ui.esc(ls['requester'])}[/bold] pide {ls['requested_mem_gb']:g} GiB para "
            f"[bold]{ui.esc(ls['model'])}[/bold] ({ui.esc(ls['job_type'])})" + (f"\n  {ui.esc(' · '.join(extra))}" if extra else ""))


def _await_answer(ag, lease_id: str, top: float, ui: UI, prompt: bool, use_popup: bool) -> tuple[float | bool | None, str]:
    """Wait for this machine's answer from the terminal line or the macOS dialog, whichever comes first.
    (None, "") if the lease got settled elsewhere (Gadget, requester gave up, TTL)."""
    import select

    pop = None
    if use_popup:
        from .popup import ApprovalPopup

        pop = ApprovalPopup(ag.lease, top)
    ask = f"  ¿Aceptar? [s = dar {top:g} GiB / un número = dar esos GiB / n = rechazar] "
    if prompt:
        _flush_stdin()  # keystrokes typed before the question never answer it
        print(ask, end="", flush=True)
    try:
        while ag.lease is not None and ag.lease["lease_id"] == lease_id and ag.lease["status"] == "pending":
            if pop is not None and (r := pop.poll()) is not None:
                if prompt:
                    print()
                return r, "pop-up"
            if prompt and select.select([sys.stdin], [], [], 0.2)[0]:
                line = sys.stdin.readline()
                if not line:  # EOF: stop reading the terminal, the dialog / Gadget can still answer
                    prompt = False
                    continue
                r = parse_approval(line, top)
                if r is not None:
                    return r, "terminal"
                ui.line("  [dim]Respondé s, n o un número de GiB.[/dim]")
                print(ask, end="", flush=True)
            elif not prompt:
                time.sleep(0.2)
        if prompt:
            print()
        return None, ""
    finally:
        if pop is not None:
            pop.close()


def _watch_agent(ag, ui: UI, prompt: bool, use_popup: bool = False) -> None:
    """Foreground loop of an agent (plain mode): narrate every state change and approve or reject from
    the terminal line and/or the macOS dialog."""
    from .agent import LeaseError

    labels = {"approved": "aprobado, esperando el corte", "fetching": "cargando su tramo …", "ready": "tramo montado, listo", "training": "sirviendo pasos",
              "idle": "libre, esperando pedidos"}
    seen = asked = None
    ended = None
    while True:
        time.sleep(0.3)
        ls, state = ag.lease, ag.current_state()
        if ls and ls["status"] in ("expired", "released", "revoked") and (ls["lease_id"], ls["status"]) != ended:
            ended = (ls["lease_id"], ls["status"])
            why = {"expired": "venció (sin actividad del que pidió)", "released": "liberado por el que pidió", "revoked": "revocado"}[ls["status"]]
            ui.line(f"  [dim]{time.strftime('%H:%M:%S')}[/dim]  lease de {ui.esc(ls.get('requester'))} {why}; memoria libre")
        if (prompt or use_popup) and ls and ls["status"] == "pending" and ls["lease_id"] != asked:
            asked = ls["lease_id"]
            _show_request(ls, ui)
            ans, via = _await_answer(ag, asked, min(ls["requested_mem_gb"], ag.max_mem_gb), ui, prompt, use_popup)
            try:
                if ans is None:
                    ui.line("  [dim]Respondido en otro lado (Gadget), o el pedido se canceló.[/dim]")
                elif ans is False:
                    ag.reject(asked, f"rejected from the {via}")
                    ui.line(f"  [red]Rechazado[/red] ({via}).")
                else:
                    ui.line(f"  [green]Aceptado[/green] ({via}): {ag.approve(asked, ans)['granted_mem_gb']:g} GiB.")
            except LeaseError as exc:  # answered from the Gadget meanwhile, the requester gave up, or it expired
                ui.line(f"  [dim]{ui.esc(exc)}[/dim]")
            continue
        key = (state, tuple(ls["assigned_layers"]) if ls and ls.get("assigned_layers") else None)
        if key != seen and state in labels:
            lay = f" · capas {key[1][0]}:{key[1][1]} (stage {ls.get('stage')})" if key[1] and state != "idle" else ""
            if seen is not None or state != "idle":
                ui.line(f"  [dim]{time.strftime('%H:%M:%S')}[/dim]  {labels[state]}{lay}")
            seen = key


def cmd_agent(a: argparse.Namespace) -> None:
    from .agent import ResourceAgent, open_gadget

    tok = _token(a)
    ui = UI(plain=a.plain)
    if a.backend == "cuda" and shutil.which("nvidia-smi") is None:
        raise SystemExit("--backend cuda, but this machine shows no NVIDIA GPU (nvidia-smi not found). On Kaggle: Settings -> Accelerator -> GPU T4 x2, restart the session and check with !nvidia-smi. "
                         "To donate CPU memory on purpose, pass --backend cpu.")
    name, mem = _my_name(a.name), _my_mem(a.max_mem, a.backend)
    try:
        ag = ResourceAgent(name, mem, a.backend, tok, a.host, a.port, model_cache=a.model_cache, auto_approve=a.auto_approve, save_dir=a.save_dir,
                           lease_ttl_s=a.lease_ttl).start()
    except OSError as exc:
        raise SystemExit(f"cannot listen on port {a.port} ({exc}). Is another `ayni share` running here? Use --port.") from None
    gadget = f"http://127.0.0.1:{ag.port}/ui"
    lan = _lan_addresses(ag.port) if a.host in ("0.0.0.0", "") else [f"http://{a.host}:{ag.port}"]
    prompt = not a.auto_approve and sys.stdin.isatty()
    how = "automática" if a.auto_approve else ("acá mismo, en esta terminal (o en el Gadget)" if prompt else "desde el Gadget")
    ui.line(f"[bold]ayni share[/bold] · [bold]{ui.esc(name)}[/bold] · {a.backend} · dona hasta [bold]{mem:g} GiB[/bold]" + (f" de {ag.hw_mem_gb:g}" if ag.hw_mem_gb else ""))
    ui.line(f"  Para pedirle memoria a esta máquina:  [cyan]ayni pull {ui.esc((lan or [gadget[:-3]])[0])}[/cyan]")
    for alt in lan[1:]:
        ui.line(f"  [dim]o por IP: {ui.esc(alt)}[/dim]")
    ui.line(f"  Aprobación {how} · Gadget: {gadget}")
    ui.json({"agent": name, "listening": f"http://{a.host}:{ag.port}", "gadget": gadget, "backend": a.backend, "max_mem_gb": mem, "hw_mem_gb": ag.hw_mem_gb, "auto_approve": a.auto_approve})
    if a.open_gadget:
        open_gadget(ag.port)
    tunnel = None
    if a.tunnel:
        from .tunnel import Tunnel

        tunnel = Tunnel(ag.port)
        url = tunnel.start()
        bar = "=" * 72
        print(f"\n{bar}\n  Agent {name} public URL:  {url}\n  coordinator uses:  ayni pull {url}\n{bar}\n", flush=True)
        ui.json({"tunnel_url": url})
    announcer = _start_announcer(a, ag, tok, name, ([tunnel.url] if tunnel and getattr(tunnel, "url", None) else []) + lan, ui)

    def _on_term(*_):  # closing the tab or `kill` must also leave the group list and free the port
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_term)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _on_term)
    from . import menubar, popup

    use_popup = a.popup and not a.auto_approve and popup.available()
    bar_proc = menubar.spawn(ag.port) if (not a.no_menubar and menubar.available()) else None
    if bar_proc is not None:
        ui.line("  [dim]Ícono en la barra de menú: desde ahí también se acepta, rechaza o revoca.[/dim]")
    tui = ui.rich and sys.stdin.isatty() and sys.stdout.isatty() and not a.no_tui
    if not tui:
        ui.line("  [green]●[/green] libre, esperando pedidos …  (Ctrl-C para dejar de compartir)")
    try:
        if tui:
            from .share_tui import run as run_tui

            run_tui(ag, ui, (([tunnel.url] if tunnel and getattr(tunnel, "url", None) else []) + lan or [gadget[:-3]])[0], use_popup)
        else:
            _watch_agent(ag, ui, prompt, use_popup)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        if announcer is not None:
            announcer.stop()  # leave the group list right away instead of waiting for the 90 s expiry
        if bar_proc is not None:
            bar_proc.terminate()
        if tunnel:
            tunnel.stop()
        ag.stop()


def _start_announcer(a: argparse.Namespace, ag, tok: str, name: str, urls: list[str], ui: UI):
    """Publish this machine in the group registry (ADR-006) so `ayni nodes` lists it without typing addresses."""
    from . import registry

    cfg = config.load()
    endpoint = None if getattr(a, "no_registry", False) else registry.url(cfg)
    if not endpoint or not urls:
        return None
    nid = registry.node_id(cfg, config.save)

    def card() -> dict:
        return {"id": nid, "name": name[:64], "urls": urls[:4], "backend": a.backend, "max_mem_gb": float(ag.max_mem_gb),
                "hw_mem_gb": ag.hw_mem_gb, "state": ag.current_state(), "version": __version__}

    def on_change(ok: bool, err: str) -> None:
        if ok:
            ui.line("  [dim]Anunciada en el registro del grupo: quien tenga la clave la ve con `ayni nodes`.[/dim]")
        else:
            ui.line(f"  [yellow]Registro del grupo no disponible ({ui.esc(err)}); igual te pueden pedir con la dirección de arriba.[/yellow]")

    ann = registry.Announcer(endpoint, tok, card, on_change=on_change)
    ann.beat()  # first one in the foreground, so its message lands before the panel takes the screen
    return ann.start()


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
        t = plan_table(ui, plan, f"ayni plan · {plan.model}")
        if ui.rich:
            ui.console.print(t)
        else:
            print(t)
    if not plan.fits:
        print(plan.diagnostic(), file=sys.stderr)
        raise SystemExit(1)


# --------------------------------------------------------------------------- run
TASKS = {  # name -> (train, held-out for the loss, unseen examples to generate before and after)
    "bank": ("bank_task_train.jsonl", "bank_task_val.jsonl", "bank_task_test.jsonl"),  # Argentine statement line -> strict 9-field JSON
    "json": ("json_task_train.jsonl", "json_task_heldout.jsonl", "json_task_heldout.jsonl"),  # reminder message -> JSON
}


def _example_data(train: str | None, held: str | None, task: str = "bank") -> tuple[str, str, str]:
    """(train, held-out, demo) files: a task that ships in the repo's examples/, unless the caller names its own files."""
    from pathlib import Path

    if train:
        return train, held or "", held or ""
    names = TASKS[task]
    for root in (Path.cwd(), Path(__file__).resolve().parent.parent):
        t, h, d = (root / "examples" / n for n in names)
        if t.is_file():
            return str(t), str(h) if h.is_file() else "", str(d) if d.is_file() else ""
    raise SystemExit(f"no training data: examples/{names[0]} is not here. Run from the repo, or pass --data file.jsonl (lines: {{'prompt','completion'}})")


def _cached_first_cuts(repo: str) -> list[int]:
    """K of every complete ``layers_0_K`` slice of this repo already in the local cache."""
    from . import fetch

    out = []
    for d in fetch.default_dir(repo, 0, 1).parent.glob("layers_0_*"):
        if (d / "split_lora_fetch.json").is_file() and not list(d.glob("*.part")):
            out.append(int(d.name.rsplit("_", 1)[-1]))
    return sorted(out)


def _cuts_reusing_cache(spec, nodes: list, cached: list[int]) -> list[int] | None:
    """The planner's cut, moved so stage 0 ends where a slice it already has ends; None if no such cut fits."""
    from . import planner

    base = planner.plan_slices(spec, nodes).cuts
    if not base or not cached:
        return None
    L = spec.n_layers
    for k in sorted(cached, key=lambda k: abs(k - base[0])):
        if not 0 < k < L:
            continue
        cuts = [k] + [round(k + (c - base[0]) * (L - k) / (L - base[0])) for c in base[1:]]
        if cuts != sorted(set(cuts)) or cuts[-1] >= L:
            continue
        if cuts == base or planner.plan_slices(spec, nodes, cuts).fits:
            return cuts
    return None


def cmd_run(a: argparse.Namespace) -> None:
    """The short way to ask: the saved pool, this machine's memory, the example data and the cut are all filled in."""
    from . import planner
    from .agent import detect_hw_mem_gb
    from .transport import Client

    ui = UI()
    peers, _lost, _err = _group_peers(_token(argparse.Namespace(token=None)), config.load().get("peers") or [])
    if not peers:
        raise SystemExit("nobody to ask: on each machine that lends memory run `ayni share` (it joins the group by itself), "
                         "then `ayni nodes` here to see them. Or name one by hand: `ayni nodes mauro-mac.local`")
    model = a.model.strip().lower()
    argv = ["pull", *peers]
    if model == "toy":
        argv += ["--toy", "--steps", str(a.steps or 10)] + (["--prompt", a.prompt] if a.prompt else [])
    else:
        spec = planner.preset_for(model)
        if spec is None or spec.toy:
            raise SystemExit(f"unknown model {a.model!r}. Use: toy, 2b, 4b, 27b")
        backend = _default_mem_backend()
        hw = detect_hw_mem_gb(backend)
        mem = planner.parse_mem(str(a.mem or config.load().get("mem") or (max(1, int(hw * 0.7)) if hw else 8)))
        train, held, demo = _example_data(a.data, a.eval_data, a.task)
        argv += ["--model", spec.name, "--my-mem", f"{mem:g}", "--train-data", train, "--steps", str(a.steps or 5), "--grad-accum", "2"]
        if held:
            argv += ["--eval-data", held]
        if a.prompt:
            argv += ["--prompt", a.prompt]
        if a.show and demo:
            argv += ["--demo-data", demo, "--demo", str(a.show)]
        if not a.fresh_cut:
            try:
                tok = _token(argparse.Namespace(token=None))
                nodes = [planner.NodeSpec(_my_name(None), mem, planner.normalize_backend(backend))]
                for url in peers:
                    info = Client(url, tok, timeout=10, retries=1).get_json("/agent/info")
                    nodes.append(planner.NodeSpec(info.get("name") or url, float(info["max_mem_gb"]), planner.normalize_backend(info.get("backend", "mlx")), url))
                cuts = _cuts_reusing_cache(spec, nodes, _cached_first_cuts(spec.repo_for(backend)))
            except Exception:
                cuts = None  # pull reports an unreachable peer properly
            if cuts:
                argv += ["--cuts", ",".join(map(str, cuts))]
                ui.line(f"[dim]Reusando el tramo 0:{cuts[0]} que esta máquina ya tiene bajado.[/dim]")
    ui.line("[dim]≡ ayni " + ui.esc(" ".join(argv)) + "[/dim]")
    ns = build_parser().parse_args(argv)
    ns.fn(ns)


# --------------------------------------------------------------------------- pull
def _demo_rows(path: str | None, n: int) -> list[dict]:
    if not path or n <= 0:
        return []
    from .data import read_jsonl

    rows = [r for r in read_jsonl(path) if "prompt" in r and "completion" in r]
    return [{"prompt": r["prompt"], "expected": r["completion"].strip()} for r in rows[:n]]


def _peer_url(u: str) -> str:
    """``mauro-mac.local`` -> ``http://mauro-mac.local:8788``; full URLs pass through."""
    u = u.strip().rstrip("/")
    if "://" in u:
        return u
    if re.fullmatch(r"[\d.]+\.local(:\d+)?", u):  # an IP takes no .local; only Mac names do
        u = u.replace(".local", "")
    return f"http://{u}" if ":" in u else f"http://{u}:{DEFAULT_PORT}"


def cmd_pull(a: argparse.Namespace) -> None:
    from . import planner
    from .pull import PullError, run_pull
    from .ui import UI

    tok = _token(a)
    ui = UI(plain=a.plain)
    peers = [_peer_url(u) for u in [*a.peer, *(a.peers or "").split(",")] if u.strip()]
    if not peers:
        peers, _lost, _err = _group_peers(tok, config.load().get("peers") or [])  # saved by hand + announced in the group registry
        if peers:
            ui.line(f"[dim]Nodos del grupo, en orden de cadena: {', '.join(p.split('://', 1)[-1] for p in peers)}[/dim]")
    if not peers:
        raise SystemExit("who do we ask? e.g. `ayni pull mauro-mac.local https://xyz.trycloudflare.com` (chain order; each one runs `ayni share`)")
    backend = a.my_backend or _default_mem_backend()
    if not a.toy and not a.train_data and not a.prompt:
        ui.line("[dim]Sin --train-data / --prompt / --toy: solo reparto y montaje de tramos.[/dim]")
    try:
        res = run_pull(
            peers, tok, _my_mem(a.my_mem, backend), backend,
            model=a.model, toy=a.toy, my_name=_my_name(a.my_name), my_model_dir=a.my_model_dir, train_data=a.train_data, eval_data=a.eval_data,
            steps=a.steps, lr=a.lr, batch=a.batch, seq=a.seq, max_len=a.max_len, grad_accum=a.grad_accum, schedule=a.schedule, warmup=a.warmup,
            prompt=a.prompt, max_new_tokens=a.max_new_tokens, wire=a.wire or ("fp32" if a.toy else "fp16"), approve_timeout=a.approve_timeout, ready_timeout=a.ready_timeout,
            save_adapters=a.save_adapters, release_after=not a.keep_leases, cuts=planner.parse_cuts(a.cuts), toy_n_layers=a.toy_n_layers,
            requested_mem=planner.parse_mem(a.request_mem) if a.request_mem else None, http_timeout=a.timeout, ui=ui,
            demo=_demo_rows(a.demo_data, a.demo), demo_max_new_tokens=a.demo_max_new_tokens,
        )
    except (PullError, planner.PlanError) as exc:
        ui.line(f"[bold red]pull abortado:[/bold red] {exc}")
        raise SystemExit(1) from None
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(res, f, indent=1, default=str)


# --------------------------------------------------------------------------- runbook
PRESETS = {
    "qwen27b-3node": {"cuts": "0:21,21:42,42:64", "mac_model": "mlx-community/Qwen3.8-27B-4bit", "gpu_model": "Qwen/Qwen3.8-27B", "names": "Smoke,Mauro,Kaggle"},
    "qwen27b-2node": {"cuts": "0:32,32:64", "mac_model": "mlx-community/Qwen3.8-27B-4bit", "gpu_model": "Qwen/Qwen3.8-27B", "names": "Smoke,Kaggle"},
    "toy-3node": {"cuts": "0:2,2:4,4:6", "toy": True, "names": "Smoke,Mauro,Kaggle"},
    "toy-2node": {"cuts": "0:3,3:6", "toy": True, "names": "Smoke,Kaggle"},
}
LAUNCHER_URL = "https://raw.githubusercontent.com/MauroTapia/shipba-persona-patch/main/kaggle/serve_last_stage.py"


RUNBOOK_TOKEN = "export SPLIT_LORA_TOKEN=<TOKEN>   # same on every machine"
RUNBOOK_SETUP = "ayni setup --token <TOKEN>   # once; the first machine runs plain `ayni setup` and gets the token"


def _runbook_manual(pre: dict, cuts: list[str], names: list[str], urls: list) -> list[dict]:
    """serve/train with fixed layers: the flow that already ran live."""
    toy_mode = pre.get("toy", False)
    tok = RUNBOOK_TOKEN
    steps = []
    last = len(cuts) - 1
    src = "--toy" if toy_mode else ""
    kag = [f"!wget -q {LAUNCHER_URL}", f"!SPLIT_LORA_TOKEN=<TOKEN> python serve_last_stage.py --stage {last} --layers {cuts[last]} --name {names[last]}" + (" --toy" if toy_mode else "")]
    alt = f"ayni serve --stage {last} --layers {cuts[last]} --last {src or '--model ' + pre['gpu_model']} --backend torch --tunnel --name {names[last]}".replace("  ", " ")
    steps.append({"machine": names[last], "role": f"stage {last} · last (loss + backward) · GPU, PyTorch", "start": "first", "commands": kag,
                  "note": f"prints 'Stage {last} public URL: https://….trycloudflare.com' → that is --gpu-url. Any Linux+CUDA box instead of Kaggle: {alt}"})
    for i in range(last - 1, 0, -1):
        mdl = "--toy" if toy_mode else f"--model ~/models/q-{cuts[i].replace(':', '-')}"
        cmds = [tok]
        if not toy_mode:
            cmds.append(f"ayni fetch --repo {pre['mac_model']} --layers {cuts[i]} --out ~/models/q-{cuts[i].replace(':', '-')}   # before the venue")
        cmds += ["caffeinate -dims &", f"ayni serve --stage {i} --layers {cuts[i]} {mdl} --backend mlx --next-url {urls[i + 1]} --wire fp16 --name {names[i]}"]
        steps.append({"machine": names[i], "role": f"stage {i} · middle relay · Mac, MLX", "start": f"after {names[i + 1]} prints its URL", "commands": cmds,
                      "note": f"prints its LAN URL; stage {i - 1} uses it as --next-url (if Wi-Fi isolates clients, add --tunnel)"})
    mdl0 = "--toy" if toy_mode else f"--model ~/models/q-{cuts[0].replace(':', '-')}"
    cmds = [tok]
    if not toy_mode:
        cmds.append(f"ayni fetch --repo {pre['mac_model']} --layers {cuts[0]} --out ~/models/q-{cuts[0].replace(':', '-')}   # before the venue")
    data = "" if toy_mode else " --data examples/json_task_train.jsonl --eval-data examples/json_task_heldout.jsonl --demo-eval 1 --save-adapters ~/adapters"
    train_args = "--steps 30 --grad-accum 2" if toy_mode else "--steps 20 --grad-accum 4 --lr 2e-4 --schedule cosine --warmup 3"
    cmds += [
        "caffeinate -dims &",
        f"ayni status --next-url {urls[1]}            # whole chain green?",
        f"ayni train --layers {cuts[0]} {mdl0} --backend mlx --next-url {urls[1]} --wire fp16 --name {names[0]} {train_args}{data}",
    ]
    steps.append({"machine": names[0], "role": "stage 0 · head (data, embedding, drives the chain) · Mac, MLX", "start": "last", "commands": cmds,
                  "note": "Ctrl-C once stops cleanly after the current step (eval + save still run). Side screen: ayni status --watch 2"})
    return steps


def _runbook_pull(pre: dict, cuts: list[str], names: list[str], urls: list, mac_mem: str) -> list[dict]:
    """agents + coordinator: every peer donates memory from its Gadget, `pull` slices, trains and generates."""
    toy_mode = pre.get("toy", False)
    last = len(cuts) - 1
    peers = " ".join(urls[1:])
    steps = [{"machine": names[last], "role": "peer · GPU agent, auto-approve + tunnel", "start": "first",
              "commands": [f"!wget -q {LAUNCHER_URL}", f"!SPLIT_LORA_TOKEN=<TOKEN> python serve_last_stage.py --agent --name {names[last]}"],
              "note": "loads nothing until the coordinator commits a slice; prints 'Agent … public URL: https://….trycloudflare.com' → that is --gpu-url"}]
    for i in range(last - 1, 0, -1):
        cache = "" if toy_mode else " --model-cache ~/models"
        steps.append({"machine": names[i], "role": "peer · Mac agent, MLX, standby", "start": "any time before the pull",
                      "commands": [RUNBOOK_SETUP, "caffeinate -dims &", f"ayni share --name {names[i]} --mem {mac_mem}{cache}"],
                      "note": f"the request shows up in that terminal (and as a notification): Enter accepts. Gadget, to revoke: http://127.0.0.1:{DEFAULT_PORT}/ui"})
    if toy_mode:
        pull = f"ayni pull {peers} --my-mem {mac_mem} --my-name {names[0]} --toy --steps 10 --prompt hola --release-after"
    else:
        inner = ",".join(c.split(":")[0] for c in cuts[1:])
        pull = (f"ayni pull {peers} --my-mem {mac_mem} --my-name {names[0]} --model qwen3.8-27b --wire fp16 --cuts {inner} "
                "--train-data examples/json_task_train.jsonl --eval-data examples/json_task_heldout.jsonl "
                "--steps 20 --grad-accum 4 --lr 2e-4 --schedule cosine --warmup 3 --save-adapters ~/adapters "
                "--prompt $'Hoy es 2026-12-13 (domingo).\\nMensaje: recordame pagarle a Juli $12.000 el viernes a las 18\\nJSON:'")
    cmds = [RUNBOOK_SETUP, "caffeinate -dims &", f"ayni plan --peers {','.join(urls[1:])} --my-mem {mac_mem} --my-backend mlx" + (" --toy" if toy_mode else "") + "   # does it fit?", pull]
    steps.append({"machine": names[0], "role": "coordinator · stage 0 (data, embedding, drives the chain) · Mac, MLX", "start": "last", "commands": cmds,
                  "note": "--cuts reuses the slices already fetched; drop it to let the planner cut by granted memory. Side screen once it trains: ayni status --next-url " + urls[1] + " --watch 2"})
    return steps


def cmd_runbook(a: argparse.Namespace) -> None:
    """Print the exact command each machine runs, in the order they must start."""
    pre = PRESETS[a.preset]
    cuts = [c.strip() for c in (a.cut or pre["cuts"]).split(",")]
    names = [x.strip() for x in (a.names or pre["names"]).split(",")]
    if len(names) != len(cuts):
        raise SystemExit(f"--names has {len(names)} entries but the cut has {len(cuts)} stages")
    from .stages import parse_layers

    spans = [parse_layers(c) for c in cuts]
    if spans[0][0] != 0 or any(spans[i][1] != spans[i + 1][0] for i in range(len(spans) - 1)):
        raise SystemExit(f"cut {cuts} does not chain: each stage must start where the previous one ends, from 0")
    n = len(cuts)
    gpu_url = a.gpu_url or "https://<kaggle>.trycloudflare.com"
    relays = [a.relay_url or f"http://{(a.relay_host or '<' + names[i].lower() + '-mac>.local')}:{DEFAULT_PORT}" for i in range(1, n - 1)]
    urls = [None, *relays, gpu_url]  # urls[i] = how stage i-1 reaches stage i
    steps = _runbook_pull(pre, cuts, names, urls, a.mac_mem) if a.flow == "pull" else _runbook_manual(pre, cuts, names, urls)
    ui = UI(mode=a.log)
    if not ui.pretty:
        print(json.dumps({"preset": a.preset, "flow": a.flow, "cuts": cuts, "steps": steps}, indent=1))
        return
    ui.rule(f"runbook · {a.preset} · {a.flow} · {' | '.join(f'{nm} {c}' for nm, c in zip(names, cuts))}")
    ui.say("  token, once:  python -c \"import secrets;print(secrets.token_urlsafe(16))\"   (share it privately, never commit it)\n")
    for k, st in enumerate(steps, 1):
        ui.say(f"  [bold]{k}. {ui.esc(st['machine'])}[/bold]  [dim]{ui.esc(st['role'])} · start {ui.esc(st['start'])}[/dim]")
        for c in st["commands"]:
            ui.say(f"     [cyan]{ui.esc(c)}[/cyan]")
        ui.say(f"     [dim]→ {ui.esc(st['note'])}[/dim]\n")


# --------------------------------------------------------------------------- rehearse
def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def cmd_rehearse(a: argparse.Namespace) -> None:
    """Whole 3-stage chain on this machine with the toy model: offline fallback and dress rehearsal."""
    import secrets
    import tempfile

    from .stages import default_backend
    from .transport import Client

    tok = secrets.token_urlsafe(12)
    mid_backend = a.middle_backend or default_backend()
    logdir = tempfile.mkdtemp(prefix="split-lora-rehearse-")
    exe = [sys.executable, "-m", "split_lora.cli"]
    p2, p1 = _free_port(), _free_port()
    common = ["--toy", "--token", tok, "--host", "127.0.0.1", "--log", "json", "--toy-n-layers", "6"]
    specs = [
        (["serve", "--stage", "2", "--layers", "4:6", "--last", "--backend", "torch", "--port", str(p2), "--name", "GPU(sim)", "--save-dir", f"{logdir}/s2"], p2),
        (["serve", "--stage", "1", "--layers", "2:4", "--next-url", f"http://127.0.0.1:{p2}", "--backend", mid_backend, "--port", str(p1), "--name", "Mac-2", "--save-dir", f"{logdir}/s1"], p1),
    ]
    procs = []
    try:
        for args, port in specs:
            log = open(f"{logdir}/stage{args[2]}.log", "w")
            procs.append(subprocess.Popen(exe + args + common, stdout=log, stderr=subprocess.STDOUT))
            t0 = time.time()
            while True:
                try:
                    Client(f"http://127.0.0.1:{port}", tok, timeout=5, retries=0).health()
                    break
                except Exception:
                    if time.time() - t0 > 60 or procs[-1].poll() is not None:
                        raise SystemExit(f"stage {args[2]} did not start; see {logdir}/stage{args[2]}.log")
                    time.sleep(0.2)
        targv = ["train", "--layers", "0:2", "--toy", "--toy-n-layers", "6", "--next-url", f"http://127.0.0.1:{p1}", "--token", tok, "--name", "Mac-1(here)",
                 "--steps", str(a.steps), "--grad-accum", "2", "--save-adapters", f"{logdir}/s0"]
        if a.log:
            targv += ["--log", a.log]
        if a.pace:
            targv += ["--pace", str(a.pace)]
        cmd_train(build_parser().parse_args(targv))
        UI(mode=a.log).say(f"  server logs + adapters: {logdir}")
    finally:
        for p in procs:
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()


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
def _add_agent_args(ag: argparse.ArgumentParser) -> None:
    ag.add_argument("--name", default=None, help="default: the name from `setup`, else the hostname")
    ag.add_argument("--port", type=int, default=DEFAULT_PORT)
    ag.add_argument("--host", default="0.0.0.0")
    ag.add_argument("--max-mem", "--mem", dest="max_mem", default=None, help="max GiB to donate (default: `setup --mem`, else half of this machine's memory)")
    ag.add_argument("--backend", choices=("mlx", "cuda", "torch", "cpu"), default="mlx" if platform.system() == "Darwin" else "cuda")
    ag.add_argument("--model-cache", default=None, help="dir with slices from `ayni fetch` (reused if layers match; else fetched here)")
    ag.add_argument("--save-dir", default="adapters", help="where this stage saves adapters when stage 0 asks")
    ag.add_argument("--auto-approve", action="store_true", help="approve every pull with min(requested, --max-mem)")
    ag.add_argument("--no-tui", action="store_true", help="line-by-line output instead of the live terminal panel")
    ag.add_argument("--no-menubar", action="store_true", help="macOS: don't show the menu bar icon")
    ag.add_argument("--popup", action="store_true", help="macOS: also ask with a native dialog when a request arrives")
    ag.add_argument("--no-registry", action="store_true", help="don't announce this machine in the group registry (ADR-006)")
    ag.add_argument("--lease-ttl", type=float, default=600.0,
                    help="seconds without activity from the requester (status polls, steps) before a lease expires and the memory is freed; 0 = never")
    ag.add_argument("--open-gadget", action="store_true", help="macOS: open the Gadget in the browser")
    ag.add_argument("--tunnel", action="store_true", help="also open a cloudflared quick tunnel and print its URL")
    ag.add_argument("--token", default=None)
    ag.add_argument("--plain", action="store_true", help="no rich output")
    ag.set_defaults(fn=cmd_agent)


HELP = """\
ayni · entrená un modelo entre varias máquinas que se prestan memoria

  Primera vez, una vez por máquina
    ayni setup                 guarda el token compartido y te da el comando para las otras máquinas

  Dar memoria
    ayni share                 esta máquina queda esperando pedidos; los aceptás con la tecla a

  Pedir y entrenar
    ayni nodes                 el grupo: cada máquina con `ayni share` aparece sola (o a mano: ayni nodes <máquina>)
    ayni run                   prueba de segundos con el modelo de juguete, sin descargar nada
    ayni run 4b                entrena Qwen3.5-4B entre todas las máquinas del pool
    ayni run 27b               entrena Qwen3.8-27B (también: 2b)

  Sin red
    ayni rehearse              toda la cadena en esta máquina, para ensayar

  `ayni run` completa solo el pool guardado, la memoria, los datos y el corte de capas. Con un modelo real entrena
  la tarea bancaria (línea de resumen argentino -> JSON de 9 campos) y responde un caso nunca visto antes y después.
  Control fino: pull, plan, status, serve, train, generate, runbook, fetch, doctor  ->  ayni <comando> --help
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ayni", usage="ayni <comando> [opciones]")
    p.format_help = lambda: HELP  # the guide above instead of argparse's flat list of every subcommand
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True, metavar="<comando>")

    ru = sub.add_parser("run", help="ask the saved pool and train: toy (default), 2b, 4b or 27b; everything else is filled in")
    ru.add_argument("model", nargs="?", default="toy", help="toy | 2b | 4b | 27b (default: toy)")
    ru.add_argument("--steps", type=int, default=None, help="optimizer steps (default: 10 toy, 5 real)")
    ru.add_argument("--prompt", default=None, help="also generate with this prompt on the same cut after training")
    ru.add_argument("--mem", default=None, help="GiB this machine puts in (default: `setup --mem`, else 70%% of its memory)")
    ru.add_argument("--data", default=None, help="train JSONL (default: the repo's examples/json_task_train.jsonl)")
    ru.add_argument("--eval-data", default=None, help="held-out JSONL (default: examples/json_task_heldout.jsonl)")
    ru.add_argument("--task", choices=tuple(TASKS), default="bank", help="bank: Argentine bank statement line -> strict JSON (default) · json: reminder -> JSON")
    ru.add_argument("--show", type=int, default=1, help="unseen examples to answer before and after training, next to the expected answer (0 = none; each token is a chain round trip)")
    ru.add_argument("--fresh-cut", action="store_true", help="let the planner cut from scratch instead of reusing a slice already downloaded here")
    ru.set_defaults(fn=cmd_run)

    s = sub.add_parser("serve", help="run stage N >= 1: middle relay (with --next-url) or last stage (loss + backward)")
    s.add_argument("--stage", type=int, required=True)
    _add_common(s)
    s.add_argument("--last", action="store_true", help="assert this is the last stage (no --next-url)")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=DEFAULT_PORT)
    s.add_argument("--tunnel", action="store_true", help="also open a cloudflared quick tunnel and print its URL")
    s.add_argument("--load-adapters", default=None, help="dir with stageN_lora.safetensors to start from")
    s.add_argument("--save-dir", default="adapters", help="where this stage saves when stage 0 asks (default ./adapters)")
    _add_model_args(s)
    s.set_defaults(fn=cmd_serve)

    t = sub.add_parser("train", help="stage 0: data + embedding + layers 0:K, drives the chain")
    t.add_argument("--stage", type=int, default=0)
    _add_common(t)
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
    t.add_argument("--pace", type=float, default=0.0, help="sleep N seconds after each step (makes toy rehearsals watchable)")
    d = t.add_argument_group("demo (generation before and after training, through the whole chain)")
    d.add_argument("--demo-prompt", action="append", default=None, help="prompt to generate before/after training (repeatable)")
    d.add_argument("--demo-eval", type=int, default=0, help="also show the first N --eval-data prompts with their expected completion")
    d.add_argument("--demo-max-new-tokens", type=int, default=64, help="each token is one round trip of the chain")
    _add_model_args(t)
    t.set_defaults(fn=cmd_train)

    g = sub.add_parser("generate", help="greedy split inference across the chain (KV cache per hop)")
    g.add_argument("--stage", type=int, default=0)
    _add_common(g)
    g.add_argument("--prompt", required=True, help="text (real model) or space-separated ids (toy)")
    g.add_argument("--max-new-tokens", type=int, default=64)
    g.add_argument("--no-cache", action="store_true", help="recompute the full sequence each token (slow, for checking)")
    g.add_argument("--load-adapters", default=None, help="stage-0 adapter dir")
    g.add_argument("--load-remote", action="store_true", help="also ask downstream stages to load from their --save-dir")
    _add_model_args(g)
    g.set_defaults(fn=cmd_generate)

    no = sub.add_parser("nodes", help="every machine in the pool: who is connected, what it offers, who it is working for")
    no.add_argument("peer", nargs="*", help="machines running `share`, in chain order; given once, they are remembered (also for `pull`)")
    no.add_argument("--watch", type=float, default=0, help="refresh every N seconds")
    no.add_argument("--forget", action="store_true", help="clear the saved list")
    no.add_argument("--json", action="store_true")
    no.add_argument("--token", default=None)
    no.add_argument("--plain", action="store_true")
    no.set_defaults(fn=cmd_nodes)

    st = sub.add_parser("status", help="table of every stage downstream: machine, backend, layers, steps applied, memory")
    _add_common(st)
    st.add_argument("--watch", type=float, default=0, help="refresh every N seconds (side screen during the demo)")
    st.set_defaults(fn=cmd_status)

    su = sub.add_parser("setup", help="once per machine: save the shared token (and this machine's name) so no command needs --token")
    su.add_argument("--token", default=None, help="the token `setup` printed on the first machine (omit there: one is generated)")
    su.add_argument("--name", default=None, help="how this machine shows up to the others (default: hostname)")
    su.add_argument("--mem", default=None, help="GiB this machine donates by default (default: half of its memory)")
    su.set_defaults(fn=cmd_setup)

    for verb, text in (("share", "give memory: wait for requests and approve them in this terminal (or in the Gadget)"), ("agent", "same as `share` (original name)")):
        ag = sub.add_parser(verb, help=text)
        _add_agent_args(ag)

    pl = sub.add_parser("plan", help="memory-aware auto-slicer: which layers go to which node")
    pl.add_argument("--model", default="qwen3.8-27b", help="preset (qwen3.8-27b, qwen3.5-4b, qwen3.5-2b, toy), its HF repos, or a local dir")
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

    pu = sub.add_parser("pull", help="ask machines running `share` for memory, auto-slice, train + generate on the same cut")
    pu.add_argument("peer", nargs="*", help="who to ask, in chain order: mauro-mac.local, 192.168.0.12, https://x.trycloudflare.com")
    pu.add_argument("--peers", default=None, help="same, comma separated (original form)")
    pu.add_argument("--my-mem", default=None, help="GiB this machine (stage 0) puts in (default: `setup --mem`, else half of its memory)")
    pu.add_argument("--my-backend", default=None, help="mlx | cuda (default: mlx on macOS)")
    pu.add_argument("--my-name", default=None)
    pu.add_argument("--model", default="qwen3.8-27b", help="preset (qwen3.8-27b, qwen3.5-4b, qwen3.5-2b), its HF repos, or a local dir")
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
    pu.add_argument("--demo-data", default=None, help="JSONL of unseen {'prompt','completion'} rows to answer before and after training")
    pu.add_argument("--demo", type=int, default=0, help="how many rows of --demo-data to answer (each token is a chain round trip)")
    pu.add_argument("--demo-max-new-tokens", type=int, default=128)
    pu.add_argument("--max-new-tokens", type=int, default=16)
    pu.add_argument("--wire", choices=tuple(protocol.WIRE_DTYPES), default=None, help="precision of H between machines (default: fp16 with a real model, fp32 with --toy)")
    pu.add_argument("--cuts", default=None, help="force boundaries, e.g. 21,42")
    pu.add_argument("--request-mem", default=None, help="GiB to request from each peer (default: what each one offers)")
    pu.add_argument("--approve-timeout", type=float, default=300.0)
    pu.add_argument("--ready-timeout", type=float, default=3600.0)
    pu.add_argument("--timeout", type=float, default=900.0, help="HTTP timeout per hop, seconds")
    pu.add_argument("--save-adapters", default=None)
    pu.add_argument("--release-after", action="store_true", help="(default now) release every peer's lease at the end")
    pu.add_argument("--keep-leases", action="store_true", help="leave the slices mounted at the end (they still expire after each peer's --lease-ttl)")
    pu.add_argument("--json-out", default=None, help="write the result (plans, losses, generation) to this file")
    pu.add_argument("--token", default=None)
    pu.add_argument("--plain", action="store_true")
    pu.set_defaults(fn=cmd_pull)

    rb = sub.add_parser("runbook", help="print the command each machine runs, in start order")
    rb.add_argument("--preset", choices=tuple(PRESETS), default="qwen27b-3node")
    rb.add_argument("--flow", choices=("manual", "pull"), default="manual", help="manual: serve/train with fixed layers; pull: agents + coordinator (auto-slice)")
    rb.add_argument("--cut", default=None, help="override the layer cut, e.g. 0:18,18:42,42:64")
    rb.add_argument("--names", default=None, help="machine labels, comma separated, stage 0 first")
    rb.add_argument("--relay-host", default=None, help="LAN name of the middle Mac, e.g. mauro-mac.local")
    rb.add_argument("--relay-url", default=None, help="full URL of the middle stage (e.g. its tunnel), instead of --relay-host")
    rb.add_argument("--gpu-url", default=None, help="public URL printed by the GPU stage")
    rb.add_argument("--mac-mem", default="11", help="pull flow: GiB each Mac donates")
    rb.add_argument("--log", choices=("auto", "pretty", "json"), default=None)
    rb.set_defaults(fn=cmd_runbook)

    r = sub.add_parser("rehearse", help="whole 3-stage chain on this machine (toy model): GPU stage in torch, middle in MLX")
    r.add_argument("--steps", type=int, default=30)
    r.add_argument("--middle-backend", choices=("mlx", "torch"), default=None)
    r.add_argument("--pace", type=float, default=0.25, help="seconds between steps, so the audience can follow")
    r.add_argument("--log", choices=("auto", "pretty", "json"), default=None)
    r.set_defaults(fn=cmd_rehearse)

    f = sub.add_parser("fetch", help="download only the tensors for a layer slice (HTTP Range)")
    f.add_argument("--repo", required=True)
    f.add_argument("--layers", default=None, help="A:B (default: all)")
    f.add_argument("--out", default=None)
    f.add_argument("--revision", default="main")
    f.add_argument("--endpoint", default=None, help="default $HF_ENDPOINT or https://huggingface.co")
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--dry-run", action="store_true", help="only read headers; print bytes needed vs total")
    f.set_defaults(fn=cmd_fetch)

    dr = sub.add_parser("doctor", help="backend availability and a /health ping of the next stage")
    _add_common(dr)
    dr.set_defaults(fn=cmd_doctor)
    return p


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    try:
        a.fn(a)
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as exc:
        from .transport import AuthError, RemoteError

        if isinstance(exc, (AuthError, RemoteError, ConnectionError, TimeoutError)):
            raise SystemExit(f"ayni {a.cmd}: {exc}") from None
        raise


if __name__ == "__main__":
    main()
