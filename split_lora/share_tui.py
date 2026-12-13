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

from .agent import LeaseError

# One accent, as in the design system (signal): it lights up only when someone asks for memory.
INK, DIM, FAINT, SIGNAL, BAD = "#EDEBE4", "#8E8A80", "#3A3936", "#FF6B33", "#FF5C5C"
ACTIVE = ("approved", "fetching", "ready")
JOB_ES = {"train": "entrenar", "infer": "generar", "train+infer": "entrenar y generar"}


def _gb(x) -> str:
    """Spanish decimal comma, no trailing zeros: 4.5 -> '4,5', 8.0 -> '8'."""
    return f"{float(x):g}".replace(".", ",")


def _layers(lay) -> str:
    """Half-open [a, b) as people read it: 21:42 -> 'capas 21–41'."""
    a, b = (int(v) for v in (lay.split(":") if isinstance(lay, str) else lay))
    return f"capas {a}–{b - 1}"


def _bar(frac: float, color: str, width: int = 24):
    """Filled part in ``color``, empty part faint: an empty bar must not look full."""
    from rich.text import Text

    frac = max(0.0, min(1.0, frac))
    full = int(round(frac * width))
    return Text.assemble(("█" * full, color), ("·" * (width - full), FAINT))


def _memory_bar(lent: float, offered: float, hw: float, width: int = 32):
    """One bar: lent (solid), offered but not lent (shaded), the rest (dotted)."""
    from rich.text import Text

    a = int(round(min(lent, hw) / hw * width))
    b = max(0, int(round(min(offered, hw) / hw * width)) - a)
    return Text.assemble(("█" * a, INK), ("▒" * b, DIM), ("·" * (width - a - b), FAINT))


def _event_line(e: dict) -> str:
    m = e.get("msg")
    if m == "pull request":
        return f"{e.get('requester', '?')} pidió {_gb(e.get('requested_mem_gb', 0))} GiB"
    if m == "approved":
        who = "aceptado solo (auto)" if e.get("by") == "auto" else "aceptaste"
        return f"{who} {_gb(e.get('granted_mem_gb', 0))} GiB"
    if m == "commit":
        return f"te tocaron las {_layers(e['layers'])}" if e.get("layers") else "te asignaron un tramo"
    if m == "ready":
        return f"tramo listo · stage {e.get('stage', '?')}"
    return {"rejected": "rechazaste el pedido", "released": "devolviste la memoria", "revoked": "devolviste la memoria",
            "expired": "la memoria volvió sola (nadie la usó)", "error": f"error: {e.get('error', '')}"}.get(m, str(m))


def render(st: dict, sel_gb: float | None, addr: str, note: str = "", now: float | None = None, last_key: str = ""):
    """Pure: ``ResourceAgent.local_state()`` -> rich renderable. ``sel_gb``: GiB picked for the pending request."""
    from rich.console import Group
    from rich.text import Text

    info, ls = st["info"], st["lease"] or {}
    L = info.get("lease") or {}
    state = info["state"]
    hw = float(info.get("hw_mem_gb") or info.get("max_mem_gb") or 1)
    lent = float(ls.get("granted_mem_gb") or 0) if ls.get("status") in ACTIVE else 0.0
    who = L.get("requester", "?")

    parts: list = [Text.assemble(("split-lora share", f"bold {INK}"), (f"   {info['name']} · {info['backend']} · {_gb(hw)} GB", DIM)), Text("")]

    def keys(*pairs):
        t = Text("  ")
        for k, what in pairs:
            t.append(k, style=f"bold {INK}")
            t.append(f" {what}     ", style=DIM)
        return t

    if state == "pending_approval":
        detail = [f"para {JOB_ES.get(L.get('job_type'), L.get('job_type', ''))} {L.get('model', '?')}".strip()]
        if L.get("proposed_layers"):
            detail.append(_layers(L["proposed_layers"]))
        if L.get("est_download_gb"):
            detail.append(f"baja ~{_gb(L['est_download_gb'])} GB")
        if L.get("est_peak_gb"):
            detail.append(f"pico ~{_gb(L['est_peak_gb'])} GiB")
        give = f"{_gb(sel_gb)} GiB" if sel_gb is not None else "-"
        parts += [Text.assemble(("⚠ ", SIGNAL), (f"{who} te pide {_gb(L.get('requested_mem_gb', 0))} GiB", f"bold {SIGNAL}")),
                  Text("  " + " · ".join(detail), style=DIM), Text(""),
                  Text.assemble(("  darle   ", DIM), (give, f"bold {INK}"), ("   + / − para cambiar", DIM)), Text(""),
                  keys(("a", "aceptar"), ("n", "rechazar"))]
    elif state in ("approved", "fetching", "ready", "training") or ls.get("status") in ACTIVE:
        head = f"aceptaste {_gb(lent)} GiB para {who}" if state == "approved" else f"prestando {_gb(lent)} GiB a {who}"
        detail = [str(L.get("model", "?"))]
        if ls.get("assigned_layers"):
            detail += [_layers(ls["assigned_layers"]), f"stage {ls.get('stage')}"]
        elif state == "approved":
            detail.append("esperando el corte")
        parts += [Text.assemble(("● ", INK), (head, f"bold {INK}")), Text("  " + " · ".join(detail), style=DIM), Text("")]
        if ls.get("status") == "fetching":
            p = float(ls.get("fetch_progress") or 0)
            tail = f"  {p:.0%}".replace("%", " %") + (f" de ~{_gb(L['est_download_gb'])} GB" if L.get("est_download_gb") else "")
            parts.append(Text.assemble(("  bajando  ", DIM), _bar(p, SIGNAL), (tail, DIM)))
        parts += [Text.assemble(("  pasos    ", DIM), (str(info.get("steps_served", 0)), INK)), Text(""),
                  keys(("r", "devolver la memoria"), ("q", "salir"))]
    elif state == "error":
        why = ls.get("error") or next((e.get("error") for e in reversed(st.get("events") or []) if e.get("msg") == "error"), "")
        parts += [Text.assemble(("✕ ", BAD), ("algo falló", f"bold {BAD}"))]
        if why:
            parts.append(Text("  " + str(why)[:200], style=INK))
        parts += [Text(""), keys(("r", "limpiar y liberar"), ("q", "salir"))]
    else:
        parts += [Text.assemble(("◌ ", DIM), ("libre · esperando pedidos", f"bold {INK}")),
                  Text.assemble(("  para que te pidan: ", DIM), (addr, INK)), Text(""),
                  keys(("+ / −", "cambiar cuánto ofrecés"), ("q", "salir"))]

    if note:
        parts += [Text(""), Text("  " + note, style=f"italic {INK}")]

    offered = float(info.get("max_mem_gb") or 0)
    summary = f"  prestás {_gb(lent)} de {_gb(hw)} GiB" if lent else f"  ofrecés hasta {_gb(offered)} de {_gb(hw)} GiB"
    parts += [Text(""), Text("─" * 72, style=FAINT), Text.assemble(("memoria  ", DIM), _memory_bar(lent, offered, hw), (summary, DIM))]
    ev = st.get("events") or []
    if ev:
        for e in ev[-3:]:
            parts.append(Text.assemble((time.strftime("%H:%M", time.localtime(e["t"])), FAINT), ("  " + _event_line(e), DIM)))
    ttl = float(info.get("lease_ttl_s") or 0)
    foot = f"si nadie la usa por {ttl / 60:g} min, la memoria vuelve sola" if ttl >= 60 else f"si nadie la usa por {ttl:.0f} s, la memoria vuelve sola"
    if last_key:
        foot += f"   ·   última tecla: {last_key}"
    parts.append(Text(foot, style=FAINT if not last_key else DIM))
    return Group(*parts)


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
