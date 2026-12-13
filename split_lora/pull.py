"""Coordinator side of a resource pull (``ayni pull``).

1. ``GET /agent/info`` on every peer (memory they offer, backend).
2. The planner proposes slices; stage 0 is this machine with ``--my-mem``.
3. ``POST /lease/request`` to every peer; wait while each human accepts / caps / rejects in their Gadget.
4. Re-plan with the memory actually granted, ``POST /lease/commit`` (last peer first, so each
   ``next_url`` points at the next peer), wait until every peer reports ``ready``.
5. Train from stage 0 with the regular loop (``runner.train_loop``), then generate on the same cut.
6. ``--release-after``: ``POST /lease/release`` to every peer.

Any reject / timeout / load error releases the other leases and raises :class:`PullError`.
"""

from __future__ import annotations

import dataclasses
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import planner, runner
from .transport import Client, RemoteError
from .ui import UI, fmt_ms


class PullError(RuntimeError):
    pass


@dataclass
class Peer:
    url: str
    client: Client
    info: dict = field(default_factory=dict)
    lease_id: str = ""
    status: str = "?"
    granted: float | None = None
    error: str | None = None
    progress: float = 0.0
    down_since: float | None = None  # first failed status poll of the current outage

    @property
    def name(self) -> str:
        return self.info.get("name") or self.url


def plan_table(ui: UI, plan: planner.Plan, title: str = "Plan de corte", extra: dict | None = None):
    cols = ["Stage", "Node", "Backend", "Memory", "Layers", "Download", "Peak", "Fits"]  # short headers: the whole table fits in 80 columns
    rows = []
    for s in plan.stages:
        fit = ("[green]yes[/green]" if s.fits else f"[red]NO (-{s.missing_gb:.2f} GiB)[/red]") if ui.rich else ("yes" if s.fits else f"NO (-{s.missing_gb:.2f} GiB)")
        rows.append([s.stage, s.node, s.backend, f"{s.mem_budget_gb:g} GiB", f"{s.layers_str} ({s.n_layers})", f"{s.est_download_gb:.2f} GB", f"{s.est_peak_gb:.2f} GiB", fit])
    cap = f"{plan.model} · {plan.n_layers} capas · cortes {plan.cuts}" + ("" if plan.fits else f" · faltan {plan.missing_gb:.2f} GiB")
    return ui.make_table(title, cols, rows, styles={c: "right" for c in cols[3:7]}, caption=cap)


def _peer_table(ui: UI, peers: list[Peer], proposed: planner.Plan, title: str):
    rows = []
    by_name = {s.url: s for s in proposed.stages}
    style = {"pending": "yellow", "approved": "green", "fetching": "magenta", "ready": "green", "rejected": "red", "error": "red", "timeout": "red", "reconnecting": "yellow"}
    for p in peers:
        st = by_name.get(p.url)
        status = p.status
        if status == "pending":
            status = "esperando que acepte"
        elif status == "reconnecting":
            status = f"sin conexión, reintentando ({time.time() - (p.down_since or time.time()):.0f} s)"
        elif status == "fetching":
            status = f"bajando tramo {p.progress:.0%}"
        if ui.rich and p.status in style:
            status = f"[{style[p.status]}]{status}[/{style[p.status]}]"
        rows.append([p.name, p.url.split("://", 1)[-1], p.info.get("backend", "?"), f"{p.info.get('max_mem_gb', '?')} GiB", st.layers_str if st else "-",
                     f"{p.granted:g} GiB" if p.granted is not None else "-", status])
    return ui.make_table(title, ["Peer", "Address", "Backend", "Offers", "Layers", "Granted", "Status"], rows)


def _release_all(peers: list[Peer], quiet: bool = True) -> None:
    for p in peers:
        if p.lease_id:
            try:
                p.client.post_json("/lease/release", {"lease_id": p.lease_id})
            except Exception:
                if not quiet:
                    raise


UNREACHABLE_GRACE_S = 90.0  # a tunnel that blips while a peer downloads or loads must not cost the whole job


def _poll(peers: list[Peer], done, timeout: float, ui: UI, render, interval: float = 0.25, grace: float = UNREACHABLE_GRACE_S) -> None:
    """Poll /lease/status until ``done(peer)`` for all peers; raise PullError on reject/error/timeout.

    A peer that stops answering gets ``grace`` seconds to come back (shown as ``reconnecting``) before the pull gives up.
    """
    t0 = time.time()
    with ui.live() as lv:
        while True:
            for p in peers:
                try:
                    s = p.client.get_json(f"/lease/status?lease_id={p.lease_id}")
                except Exception as exc:
                    p.down_since = p.down_since or time.time()
                    out = time.time() - p.down_since
                    if out > grace:
                        p.status, p.error = "error", f"unreachable for {out:.0f}s: {str(exc)[:200]}"
                    else:
                        p.status, p.error = "reconnecting", None
                    continue
                p.down_since = None
                p.status, p.granted, p.progress = s["status"], s.get("granted_mem_gb"), float(s.get("fetch_progress") or 0)
                p.error = s.get("error") or s.get("reason")
            lv.update(render())
            bad = [p for p in peers if p.status in ("rejected", "error", "revoked", "released", "expired", "none")]
            if bad:
                p = bad[0]
                raise PullError(f"{p.name} ({p.url}): lease {p.status}" + (f" — {p.error}" if p.error else ""))
            if all(done(p) for p in peers):
                return
            if time.time() - t0 > timeout:
                late = [p.name for p in peers if not done(p)]
                for p in peers:
                    if not done(p):
                        p.status = "timeout"
                lv.update(render())
                raise PullError(f"timeout after {timeout:.0f}s waiting for {', '.join(late)}")
            time.sleep(interval)


def run_pull(
    peers: list[str],
    token: str,
    my_mem: float,
    my_backend: str = "mlx",
    model: str = "qwen3.8-27b",
    toy: bool = False,
    my_name: str | None = None,
    my_model_dir: str | None = None,
    train_data: str | None = None,
    eval_data: str | None = None,
    steps: int = 10,
    lr: float | None = None,
    batch: int = 1,
    seq: int = 16,
    max_len: int = 256,
    grad_accum: int = 1,
    schedule: str = "constant",
    warmup: int = 0,
    prompt: str | None = None,
    max_new_tokens: int = 16,
    wire: str = "fp32",
    approve_timeout: float = 300.0,
    ready_timeout: float = 3600.0,
    save_adapters: str | None = None,
    release_after: bool = True,
    cuts: list[int] | None = None,
    toy_n_layers: int = 6,
    toy_seed: int = 1234,
    requested_mem: float | None = None,
    poll_interval: float = 0.25,
    http_timeout: float = 900.0,
    ui: UI | None = None,
    demo: list[dict] | None = None,
    demo_max_new_tokens: int = 128,
) -> dict:
    """Run the whole resource-pull flow from stage 0. Returns plans, losses, generation and lease ids.

    Leases are released on any exit (error, Ctrl-C, or the end of the job) unless ``release_after=False``;
    even then each agent expires an untouched lease after its ``--lease-ttl``."""
    ui = ui or UI()
    if not peers:
        raise PullError("no --peers given")
    spec = planner.resolve_model_spec(model, toy=toy, warn=lambda m: ui.line(f"[yellow]{m}[/yellow]"))
    if toy:
        spec = dataclasses.replace(spec, n_layers=toy_n_layers)
    my_backend = planner.normalize_backend(my_backend)
    me = my_name or socket.gethostname().split(".")[0] or "coordinator"
    ps = [Peer(u.rstrip("/"), Client(u, token, timeout=http_timeout, retries=2, backoff=0.2)) for u in peers]
    result: dict[str, Any] = {"model": spec.name, "peers": [p.url for p in ps]}

    # 1 · discover
    for p in ps:
        try:
            p.info = p.client.get_json("/agent/info")
        except Exception as exc:
            raise PullError(f"cannot reach agent {p.url}: {exc}") from exc
    busy = [p for p in ps if p.info.get("state") not in ("idle",)]
    if busy:
        raise PullError("busy peers: " + ", ".join(f"{p.name} is {p.info.get('state')}" for p in busy))

    def nodes(mems: list[float]) -> list[planner.NodeSpec]:
        return [planner.NodeSpec(me, my_mem, my_backend)] + [planner.NodeSpec(p.name, m, p.info.get("backend", "mlx"), p.url) for p, m in zip(ps, mems)]

    # 2 · propose
    proposed = planner.plan_slices(spec, nodes([float(p.info.get("max_mem_gb") or 0) for p in ps]), cuts)
    _show(ui, plan_table(ui, proposed, "Propuesta (con la memoria que ofrece cada peer)"))
    if not proposed.fits:
        raise PullError(proposed.diagnostic())
    result["proposed"] = proposed.to_dict()

    # 3 · request leases
    job = "train+infer" if (toy or train_data) and prompt else ("train" if (toy or train_data) else "infer")
    try:
        for p, st in zip(ps, proposed.stages[1:]):
            p.lease_id = uuid.uuid4().hex  # the requester's capability for commit/release: keep it unguessable
            want = requested_mem if requested_mem is not None else float(p.info.get("max_mem_gb") or st.est_peak_gb)
            s = p.client.post_json("/lease/request", {
                "lease_id": p.lease_id, "requester": me, "model": spec.name if (toy or planner.preset_for(model)) else model,
                "requested_mem_gb": want, "proposed_layers": list(st.layers), "job_type": job, "toy": toy,
                "est_download_gb": round(st.est_download_gb, 2), "est_peak_gb": round(st.est_peak_gb, 2),
            })
            p.status, p.granted = s["status"], s.get("granted_mem_gb")
        waiting = [p.name for p in ps if p.status != "approved"]
        if waiting:
            ui.line(f"[yellow]Esperando que acepten:[/yellow] [bold]{', '.join(waiting)}[/bold] (en su terminal de `ayni share` o en su Gadget; {approve_timeout:.0f} s de espera)")
        _poll(ps, lambda p: p.status == "approved", approve_timeout, ui, lambda: _peer_table(ui, ps, proposed, "Resource pull · pidiendo memoria"), poll_interval)

        # 4 · final plan with granted memory, commit last -> first
        final = planner.plan_slices(spec, nodes([float(p.granted) for p in ps]), cuts)
        if not final.fits:
            raise PullError("with the memory actually granted:\n" + final.diagnostic())
        prefetch = None
        if not toy and (train_data or prompt):
            src0 = _stage0_source(model, my_model_dir, my_backend)
            if not Path(src0).expanduser().is_dir():
                s0 = final.stages[0]
                ui.line(f"[dim]Bajando tu tramo {s0.layers_str} ({s0.est_download_gb:.1f} GB) en paralelo con los peers.[/dim]")
                prefetch = _prefetch_own_slice(src0, tuple(s0.layers))
        nxt: str | None = None
        for i in range(len(ps) - 1, -1, -1):
            p, st = ps[i], final.stages[i + 1]
            body = {"lease_id": p.lease_id, "stage": st.stage, "layers": st.layers_str, "next_url": nxt, "last": nxt is None, "wire": wire,
                    "model": spec.name if (toy or planner.preset_for(model)) else model, "toy": toy, "toy_n_layers": toy_n_layers, "toy_seed": toy_seed,
                    "est_peak_gb": st.est_peak_gb}
            p.client.post_json("/lease/commit", body)
            nxt = p.url
        _poll(ps, lambda p: p.status == "ready", ready_timeout, ui, lambda: _peer_table(ui, ps, final, "Resource pull · montando tramos"), poll_interval)
        if prefetch:
            _await_prefetch(*prefetch, ps, ui)
    except (RemoteError, ConnectionError, OSError) as exc:
        _release_all(ps)
        raise PullError(f"pull failed: {exc}") from exc
    except BaseException:  # PullError, Ctrl-C, anything: never leave a peer holding memory for us
        _release_all(ps)
        raise
    result["plan"] = final.to_dict()
    result["leases"] = {p.url: p.lease_id for p in ps}
    _show(ui, plan_table(ui, final, "Cluster listo · corte final (memoria concedida)"))

    # 5 · stage 0: train, then generate on the same cut
    ok = False
    try:
        if toy or train_data or prompt:
            result.update(_run_stage0(ui, final, ps, token, toy, model, my_backend, my_model_dir, train_data, eval_data, steps, lr, batch, seq, max_len, grad_accum,
                                      schedule, warmup, prompt, max_new_tokens, wire, save_adapters, toy_n_layers, toy_seed, http_timeout,
                                      demo=demo, demo_max_new_tokens=demo_max_new_tokens))
        ok = True
    finally:
        if release_after or not ok:  # an aborted job always gives the memory back
            _release_all(ps)
            result["released"] = True
            ui.line(f"[dim]Leases liberados en {len(ps)} peers.[/dim]")
        else:
            result["released"] = False
            ttl = min((float(p.info.get("lease_ttl_s") or 0) for p in ps), default=0)
            ui.line(f"[yellow]Tramos montados en {len(ps)} peers (--keep-leases).[/yellow] Se liberan solos tras {ttl:.0f} s sin uso, o con Revocar en su Gadget.")
    return result


def _stage0_source(model: str, my_model_dir: str | None, my_backend: str) -> str:
    """What stage 0 loads: its own slice dir, else the checkpoint this backend uses for the model (a repo id: only its slice is fetched)."""
    spec = planner.preset_for(model)
    return my_model_dir or (spec.repo_for(my_backend) if spec else model)


def _prefetch_own_slice(src: str, layers: tuple[int, int]) -> tuple[threading.Thread, dict]:
    """Download stage 0's slice in the background while the peers fetch theirs (``resolve_model`` skips what is already there)."""
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            from .stages import resolve_model

            box["path"] = str(resolve_model(src, layers[0], layers[1], quiet=True))
        except BaseException as exc:  # surfaced by _await_prefetch, in the caller's thread
            box["error"] = exc

    t = threading.Thread(target=run, daemon=True, name="split-lora-prefetch")
    t.start()
    return t, box


def _await_prefetch(t: threading.Thread, box: dict, peers: list[Peer], ui: UI, every: float = 5.0) -> None:
    """Wait for the local download. Status polls count as activity, so the peers keep their leases while we do."""
    if t.is_alive():
        ui.line("[dim]Tu tramo todavía se está bajando; los peers ya están listos y esperan.[/dim]")
    while t.is_alive():
        t.join(every)
        for p in peers:
            try:
                p.client.get_json(f"/lease/status?lease_id={p.lease_id}")
            except Exception:
                pass  # a dead peer is reported by the next real call
    if "error" in box:
        raise PullError(f"could not fetch your slice: {box['error']}") from box["error"]


def same_answer(got: str, expected: str | None) -> bool:
    """Exact match on the parsed JSON when both sides are JSON (key order and spacing do not count), else on the text."""
    import json

    if expected is None:
        return False
    try:
        return json.loads(got) == json.loads(expected)
    except ValueError:
        return got.strip() == expected.strip()


def _show(ui: UI, renderable) -> None:
    if ui.rich:
        ui.console.print(renderable)
    else:
        ui.line(renderable)


def _stage0_backend(be: str, toy: bool) -> str:
    import importlib.util

    if be == "mlx" and importlib.util.find_spec("mlx") is not None:
        return "mlx"
    if be == "mlx" and not toy:
        raise PullError("--my-backend mlx needs mlx installed (pip install 'split-lora[mlx]')")
    return "torch"


def _run_stage0(ui, final, ps, token, toy_mode, model, my_backend, my_model_dir, train_data, eval_data, steps, lr, batch, seq, max_len, grad_accum,
                schedule, warmup, prompt, max_new_tokens, wire, save_adapters, toy_n_layers, toy_seed, http_timeout,
                demo: list[dict] | None = None, demo_max_new_tokens: int = 128) -> dict:
    from . import toy as toymod
    from .node import ChainHead
    from .stages import build_segment

    s0 = final.stages[0]
    be = _stage0_backend(my_backend, toy_mode)
    if toy_mode:
        seg = build_segment(be, s0.layers, toy_cfg=toymod.ToyConfig(n_layers=toy_n_layers, seed=toy_seed), lr=lr)
        src = None
    else:
        src = _stage0_source(model, my_model_dir, my_backend)
        seg = build_segment(be, s0.layers, model=src, lr=lr)
    head = ChainHead(seg, ps[0].url, token, wire=wire, timeout=http_timeout)
    chain = head.health()
    out: dict = {"chain_ok": bool(chain.get("ok"))}
    slices = " | ".join(f"{s.node}:{s.layers_str}" for s in final.stages)
    demo = [dict(it) for it in (demo or [])] if not toy_mode else []

    def answer(when: str) -> None:
        """Generate each demo prompt on the chain as it is now. Never fatal: it is a showcase, the training is the job."""
        if not demo:
            return
        ui.line(f"[dim]Generando {len(demo)} ejemplo(s) {'antes' if when == 'before' else 'después'} de entrenar (cada token es una vuelta de la cadena) …[/dim]")
        try:
            for it in demo:
                it[when] = runner.generate(head, seg, False, src, it["prompt"], demo_max_new_tokens, one_line=True)["text"].strip().split("\n")[0]
        except Exception as exc:
            ui.line(f"[yellow]No se pudo generar el ejemplo ({type(exc).__name__}: {str(exc)[:120]}); el entrenamiento sigue.[/yellow]")
            demo.clear()

    if toy_mode or train_data:
        answer("before")
        batch_fn, held = runner.make_batches(seg, toy_mode, src, train_data, eval_data, batch, seq, max_len)
        rows: list[list] = []
        ev: dict = {}
        chain: dict = {}  # last optimizer step: time each machine spent on its slice, and the network

        def render():
            if not ui.rich:
                return ""
            from rich.console import Group

            cap = "corte: " + slices + "".join(f"\nheld-out {k}: {v:.4f}" for k, v in ev.items())
            t = ui.make_table("Entrenando en el cluster", ["Step", "Loss", "fwd ms", "net ms", "bwd ms", "hops ms", "lr"], rows[-12:],
                              styles={c: "right" for c in ("Loss", "fwd ms", "net ms", "bwd ms")}, caption=cap)
            if not chain:
                return Group(t)
            top = max([*chain["times"].values(), chain["net"], 1e-9])
            bar = lambda ms, color: f"[{color}]{'█' * max(1, round(16 * ms / top))}[/{color}]"  # noqa: E731
            who = [[s.node, s.backend, f"capas {s.layers_str}", fmt_ms(chain["times"].get(s.stage)), bar(chain["times"].get(s.stage, 0.0), "cyan")] for s in final.stages]
            who.append(["red", "", "H ↓  dL/dH ↑", fmt_ms(chain["net"]), bar(chain["net"], "yellow")])
            t2 = ui.make_table(f"Paso {chain['step']} · dónde corrió", ["Máquina", "", "Su parte", "Tiempo", ""], who, styles={"Tiempo": "right"})
            return Group(t, t2)

        with ui.live() as lv:
            def emit(d: dict) -> None:
                if "eval" in d:
                    ev[str(d["eval"])] = d["loss"]
                    if not ui.rich:
                        ui.line(f"eval {d['eval']}: loss {d['loss']:.4f}")
                elif "step" in d:
                    rows.append([d["step"] + 1, f"{d['loss']:.4f}", f"{d['fwd_ms']:.1f}", f"{d['rtt_ms']:.1f}", f"{d['bwd_ms']:.1f}",
                                 "/".join(f"{x:.0f}" for x in d["hops_ms"] if x is not None), f"{d['lr']:.1e}"])
                    if not ui.rich:
                        ui.line(f"step {d['step'] + 1:>3}  loss {d['loss']:.4f}  fwd {d['fwd_ms']:.1f} ms  net {d['rtt_ms']:.1f} ms  bwd {d['bwd_ms']:.1f} ms  [{slices}]")
                if ui.rich:
                    lv.update(render())

            def on_step(s: int, micros: list, lr: float) -> None:
                selfs: dict[int, float] = {}
                for m in micros:
                    for h in m.get("hops", []):
                        if h.get("self_ms") is not None:
                            selfs[h["stage"]] = selfs.get(h["stage"], 0.0) + h["self_ms"]
                rtt = sum(m["rtt_ms"] for m in micros)
                chain.update(step=s + 1, times={0: sum(m["fwd_ms"] + m["bwd_ms"] for m in micros), **selfs}, net=max(0.0, rtt - sum(selfs.values())))
                if ui.rich:
                    lv.update(render())
                else:
                    ui.line("     " + " · ".join(f"{st.node} {fmt_ms(chain['times'].get(st.stage))}" for st in final.stages) + f" · red {fmt_ms(chain['net'])}")

            tr = runner.train_loop(head, batch_fn, held, steps, grad_accum, runner.base_lr_of(seg), schedule, warmup, 0, emit=emit, on_step=on_step)
        out["train"] = tr
        if tr["eval_before"] is not None:
            ui.line(f"Held-out loss: [bold]{tr['eval_before']:.4f} -> {tr['eval_after']:.4f}[/bold]  ({steps} pasos, {tr['seconds']} s)")
        if save_adapters:
            out["saved"] = head.save(save_adapters)
            ui.line(f"Adapters guardados: cada stage guardó su tramo (stage 0 en {save_adapters}).")
    answer("after")
    if demo:
        for it in demo:
            it["hit"] = same_answer(it.get("after", ""), it.get("expected"))
        out["demo"] = demo
        shown = UI(plain=not ui.rich, file=ui.file, mode="pretty")  # the comparison is for people: always the readable form
        shown.before_after(demo)
    if prompt:
        g = runner.generate(head, seg, toy_mode, src, prompt, max_new_tokens, strict_toy_ids=False)
        out["generate"] = g
        if toy_mode:
            ui.line(f"Inferencia en el mismo corte ({slices}): prompt {prompt!r} -> ids {g['prompt_ids']} -> nuevos {g['new_ids']}")
        else:
            ui.line(f"Inferencia en el mismo corte ({slices}):\n[bold]{g['text']}[/bold]\n[dim]{g['new_tokens']} tokens, {g['ms_per_token']} ms/token[/dim]")
    return out
