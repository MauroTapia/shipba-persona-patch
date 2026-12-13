"""Terminal panel for ``split-lora share``: the Gadget, in the terminal.

One live panel (rich, already a dependency) with the agent's state, the memory donated, the
current lease (who, model, layers, download progress, steps served) and the last events.
Keys, read without Enter: ``a`` accept, ``n`` reject, ``+``/``-`` change the GiB to give,
``r`` revoke, ``q`` quit. Keystrokes typed before a request arrives are discarded, and Enter
does nothing: memory is only given by an explicit ``a``. A macOS dialog (``popup.py``) can answer
the same request; whichever answers first wins (the Gadget too).
"""

from __future__ import annotations

import contextlib
import select
import sys
import time
from typing import Any

from .agent import LeaseError

BADGES = {
    "idle": ("LIBRE · esperando pedidos", "bold white on grey23"),
    "pending_approval": ("PEDIDO ENTRANTE", "bold black on yellow"),
    "approved": ("APROBADO · esperando el corte", "bold black on green"),
    "fetching": ("BAJANDO TRAMO", "bold white on magenta"),
    "ready": ("SIRVIENDO STAGE", "bold black on cyan"),
    "training": ("ENTRENANDO", "bold black on bright_green"),
    "error": ("ERROR", "bold white on red"),
}
ACTIVE = ("approved", "fetching", "ready")
EVENT_ES = {"pull request": "pedido", "approved": "aprobado", "rejected": "rechazado", "commit": "tramo asignado", "ready": "tramo montado",
            "released": "liberado", "revoked": "revocado", "expired": "vencido", "error": "error"}


def _bar(frac: float, color: str, width: int = 28):
    """Filled part in ``color``, empty part dim: an empty bar must not look full."""
    from rich.text import Text

    frac = max(0.0, min(1.0, frac))
    full = int(round(frac * width))
    return Text.assemble(("█" * full, color), ("·" * (width - full), "grey35"))


def render(st: dict, sel_gb: float | None, addr: str, note: str = "", now: float | None = None, last_key: str = ""):
    """Pure: ``ResourceAgent.local_state()`` -> rich renderable. ``sel_gb``: GiB picked for the pending request."""
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    now = now or time.time()
    info, ls = st["info"], st["lease"]
    L = info.get("lease") or {}
    state = info["state"]
    label, style = BADGES.get(state, (state.upper(), "bold"))
    if state == "ready" and ls.get("stage") is not None:
        label += f" {ls['stage']}"

    head = Text.assemble((f" {label} ", style), "  ", (f"{info['name']}", "bold"), f" · {info['backend']} · v{info['version']}")

    hw = float(info.get("hw_mem_gb") or info.get("max_mem_gb") or 1)
    donated = float(ls.get("granted_mem_gb") or 0) if ls.get("status") in ACTIVE else 0.0
    mem = Table.grid(padding=(0, 1))
    mem.add_column(style="dim", width=10)
    mem.add_column()
    mem.add_row("Donando", Text.assemble(_bar(donated / hw, "green"), f"  {donated:g} / {hw:g} GiB"))
    hint = ("   + / - para cambiar", "dim") if state == "idle" else ""
    mem.add_row("Ofrece", Text.assemble(_bar(float(info["max_mem_gb"]) / hw, "blue"), f"  hasta {info['max_mem_gb']:g} GiB", hint))

    parts: list[Any] = [head, Text(""), mem]

    if state == "pending_approval":
        req = Table.grid(padding=(0, 1))
        req.add_column(style="dim", width=10)
        req.add_column()
        req.add_row("Pide", Text.assemble((str(L.get("requester", "?")), "bold"), f"  {L.get('requested_mem_gb', 0):g} GiB"))
        req.add_row("Modelo", f"{L.get('model', '?')} ({L.get('job_type', '')})")
        if L.get("proposed_layers"):
            req.add_row("Capas", "%d:%d" % tuple(L["proposed_layers"]))
        if L.get("est_download_gb"):
            req.add_row("Disco", f"~{L['est_download_gb']:g} GB a bajar")
        if L.get("est_peak_gb"):
            req.add_row("Pico", f"{L['est_peak_gb']:g} GiB estimado")
        req.add_row("Darle", Text(f"{sel_gb:g} GiB" if sel_gb is not None else "-", style="bold yellow"))
        parts += [Text(""), Panel(req, title="pedido de memoria", border_style="yellow"),
                  Text.assemble(("  a", "bold green"), " aceptar   ", ("n", "bold red"), " rechazar   ", ("+ / -", "bold"), " cambiar GiB")]
    elif ls.get("status") in ACTIVE:
        cur = Table.grid(padding=(0, 1))
        cur.add_column(style="dim", width=10)
        cur.add_column()
        cur.add_row("Para", f"{L.get('requester', '?')} · {L.get('model', '?')}")
        if ls.get("assigned_layers"):
            cur.add_row("Tramo", "capas %d:%d · stage %s" % (*ls["assigned_layers"], ls.get("stage")))
        if ls.get("status") == "fetching":
            p = float(ls.get("fetch_progress") or 0)
            cur.add_row("Bajando", Text.assemble(_bar(p, "magenta"), f"  {p:.0%}"))
        cur.add_row("Pasos", str(info.get("steps_served", 0)))
        parts += [Text(""), Panel(cur, title="prestando", border_style="cyan")]

    ev = st.get("events") or []
    if ev:
        log = Text()
        for e in ev[-6:]:
            extra = " ".join(f"{k}={v}" for k, v in e.items() if k not in ("t", "msg"))
            log.append(time.strftime("%H:%M:%S", time.localtime(e["t"])), style="dim")
            log.append(f"  {EVENT_ES.get(e['msg'], e['msg'])}  ")
            log.append(extra + "\n", style="dim")
        parts += [Text(""), log]

    foot = Text.assemble(("  r", "bold"), " revocar   ", ("q", "bold"), " salir     ", (f"pull {addr}", "cyan"),
                         (f"     tecla: {last_key}" if last_key else "     (todavía no llegó ninguna tecla)", "dim"))
    if note:
        parts += [Text(""), Text(note, style="italic")]
    parts += [Text(""), foot]
    return Panel(Group(*parts), title="split-lora share", subtitle=f"lease vence tras {info.get('lease_ttl_s', 0):.0f} s sin actividad", border_style="grey50")


@contextlib.contextmanager
def _cbreak():
    """Single keystrokes without Enter, no echo; always restored."""
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield fd
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _key(fd: int, timeout: float) -> str | None:
    import os

    if select.select([fd], [], [], timeout)[0]:
        return os.read(fd, 1).decode(errors="ignore")
    return None


def _flush(fd: int) -> None:
    import termios

    with contextlib.suppress(Exception):
        termios.tcflush(fd, termios.TCIFLUSH)


def run(ag, ui, addr: str, use_popup: bool) -> None:
    """Blocks until ``q`` or Ctrl-C."""
    from rich.live import Live

    from . import popup as popmod

    asked = None  # lease id we are deciding on
    sel: float | None = None
    pop = None
    note = ""
    last_key = ""

    def decide(lid: str, ans: float | bool, via: str) -> str:
        try:
            if ans is False:
                ag.reject(lid, f"rejected from the {via}")
                return f"Rechazado ({via})."
            return f"Aceptado ({via}): {ag.approve(lid, float(ans))['granted_mem_gb']:g} GiB."
        except LeaseError as exc:
            return str(exc)

    with _cbreak() as fd, Live(render(ag.local_state(), sel, addr), console=ui.console, refresh_per_second=8, transient=False) as live:
        try:
            while True:
                ls = ag.lease
                pending = ls is not None and ls["status"] == "pending"
                if pending and ls["lease_id"] != asked:  # new request
                    asked = ls["lease_id"]
                    sel = min(float(ls["requested_mem_gb"]), ag.max_mem_gb)
                    _flush(fd)  # keys typed before the question never answer it
                    note = ""
                    if use_popup:
                        pop = popmod.ApprovalPopup(ls, sel)
                if not pending and pop is not None:  # settled elsewhere (Gadget, requester, TTL)
                    pop.close()
                    pop = None
                if pending and pop is not None:
                    r = pop.poll()
                    if r is not None:
                        pop = None
                        note = decide(asked, r, "pop-up")
                k = _key(fd, 0.12)
                if k:
                    last_key = {"\r": "Enter", "\n": "Enter", " ": "espacio", "\x1b": "Esc"}.get(k, k if k.isprintable() else repr(k))
                    note = ""
                    if k in ("q", "Q"):
                        break
                    if ag.lease is not None and ag.lease["status"] == "pending" and asked == ag.lease["lease_id"]:
                        if k in ("a", "A", "s", "S"):
                            note = decide(asked, sel, "terminal")
                        elif k in ("n", "N"):
                            note = decide(asked, False, "terminal")
                        elif k in ("+", "="):
                            sel = min(ag.max_mem_gb, (sel or 0) + 1)
                        elif k in ("-", "_"):
                            sel = max(1.0, (sel or 1) - 1)
                        if pop is not None and ag.lease["status"] != "pending":
                            pop.close()
                            pop = None
                    elif k in ("r", "R"):
                        if ag.lease is not None and ag.lease["status"] in ACTIVE + ("error",):
                            with contextlib.suppress(LeaseError):
                                ag.release(None, "revoked")
                            note = "Revocado: tramo desmontado, memoria libre."
                        else:
                            note = "No hay nada que revocar: no estás prestando memoria."
                    elif k in ("+", "=", "-", "_"):  # idle: change what this machine offers (= and _ for keyboards without + / - unshifted)
                        hw = float(ag.hw_mem_gb or ag.max_mem_gb)
                        with ag.lock:
                            ag.max_mem_gb = max(1.0, min(hw, ag.max_mem_gb + (1 if k in ("+", "=") else -1)))
                        note = f"Ahora ofrecés hasta {ag.max_mem_gb:g} GiB (vale para el próximo pedido)."
                    elif k in ("a", "A", "n", "N"):
                        note = "No hay ningún pedido esperando respuesta."
                live.update(render(ag.local_state(), sel if pending else None, addr, note, last_key=last_key))
        finally:
            if pop is not None:
                pop.close()
