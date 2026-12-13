"""macOS menu bar icon for ``split-lora share``.

A separate process (``python -m split_lora.menubar --port 8788``) that ``share`` starts by
itself. It talks to the agent over the same loopback-only endpoints as the Gadget
(``/local/state``, ``/local/approve``, ``/local/reject``, ``/local/revoke``), so it holds no
token and can crash or be closed without touching the lease.

Title in the bar: ``SL ◌`` idle, ``SL ⚠ 8G`` request waiting, ``SL ↓ 42%`` fetching,
``SL ● 8G`` lending. Click it for the details and Aceptar / Rechazar / Revocar.
Accepting is always a click on an item that says how much: there is no default.
Needs ``rumps`` (``pip install 'split-lora[menubar]'``); without it ``share`` just skips the icon.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import subprocess
import sys
import urllib.request
import webbrowser

ACTIVE = ("approved", "fetching", "ready")


def available() -> bool:
    return platform.system() == "Darwin" and importlib.util.find_spec("rumps") is not None


def spawn(port: int) -> subprocess.Popen | None:
    try:
        return subprocess.Popen([sys.executable, "-m", "split_lora.menubar", "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None


def title_for(st: dict | None) -> str:
    """Pure: ``/local/state`` -> text shown in the menu bar."""
    if st is None:
        return "SL ✕"
    info, ls = st["info"], st["lease"]
    state = info["state"]
    if state == "pending_approval":
        return f"SL ⚠ {(info.get('lease') or {}).get('requested_mem_gb', 0):g}G"
    if state == "fetching":
        return f"SL ↓ {float(ls.get('fetch_progress') or 0):.0%}"
    if state in ("approved", "ready", "training"):
        return f"SL ● {float(ls.get('granted_mem_gb') or 0):g}G"
    if state == "error":
        return "SL ⚠ error"
    return "SL ◌"


def grant_options(requested: float, max_mem: float) -> list[float]:
    """GiB amounts offered as menu items: the request (capped), half of it, and a minimum of 1."""
    top = min(float(requested), float(max_mem))
    opts = [top, round(top / 2, 1), 1.0]
    out: list[float] = []
    for g in opts:
        if g >= 1.0 and g not in out:
            out.append(g)
    return out


class _Client:
    def __init__(self, port: int):
        self.base = f"http://127.0.0.1:{port}"

    def state(self) -> dict | None:
        try:
            with urllib.request.urlopen(self.base + "/local/state", timeout=2) as r:
                return json.loads(r.read())
        except Exception:
            return None

    def post(self, path: str, body: dict) -> dict | None:
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return json.loads(r.read())
        except Exception:
            return None


def main(argv: list[str] | None = None) -> None:
    import rumps

    p = argparse.ArgumentParser(prog="split-lora menubar")
    p.add_argument("--port", type=int, default=8788)
    a = p.parse_args(argv)
    cli = _Client(a.port)

    try:  # no Dock icon, only the menu bar item
        import AppKit

        AppKit.NSApplication.sharedApplication().setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
    except Exception:
        pass

    app = rumps.App("split-lora", title="SL ◌", quit_button=None)
    last = {"key": None, "misses": 0}

    def item(text: str, cb=None):
        return rumps.MenuItem(text, callback=cb)

    def rebuild(st: dict | None) -> None:
        app.menu.clear()
        if st is None:
            app.menu.update([item("split-lora share no responde"), None, item("Cerrar ícono", lambda _: rumps.quit_application())])
            return
        info, ls = st["info"], st["lease"]
        L = info.get("lease") or {}
        rows: list = [item(f"{info['name']} · {info['backend']} · ofrece hasta {info['max_mem_gb']:g} GiB"), None]
        if info["state"] == "pending_approval" and ls.get("lease_id"):
            lid = ls["lease_id"]
            rows.append(item(f"{L.get('requester', '?')} pide {L.get('requested_mem_gb', 0):g} GiB · {L.get('model', '?')}"))
            det = []
            if L.get("proposed_layers"):
                det.append("capas %d:%d" % tuple(L["proposed_layers"]))
            if L.get("est_download_gb"):
                det.append(f"baja ~{L['est_download_gb']:g} GB")
            if L.get("est_peak_gb"):
                det.append(f"pico {L['est_peak_gb']:g} GiB")
            if det:
                rows.append(item(" · ".join(det)))
            rows.append(None)
            for g in grant_options(L.get("requested_mem_gb", 0), info["max_mem_gb"]):
                rows.append(item(f"Aceptar · dar {g:g} GiB", lambda _, g=g: cli.post("/local/approve", {"lease_id": lid, "granted_mem_gb": g})))
            rows.append(item("Rechazar", lambda _: cli.post("/local/reject", {"lease_id": lid, "reason": "rejected from the menu bar"})))
        elif ls.get("status") in ACTIVE:
            rows.append(item(f"Prestando a {L.get('requester', '?')} · {L.get('model', '?')}"))
            if ls.get("assigned_layers"):
                rows.append(item("capas %d:%d · stage %s" % (*ls["assigned_layers"], ls.get("stage"))))
            rows.append(item(f"Pasos servidos: {info.get('steps_served', 0)}"))
            rows.append(None)
            rows.append(item("Revocar · soltar memoria", lambda _: cli.post("/local/revoke", {"lease_id": ls.get("lease_id")})))
        else:
            rows.append(item("Libre, esperando pedidos"))
        rows += [None, item("Abrir Gadget", lambda _: webbrowser.open(cli.base + "/ui")), item("Cerrar ícono", lambda _: rumps.quit_application())]
        app.menu.update(rows)

    def tick(_=None) -> None:
        st = cli.state()
        if st is None:
            last["misses"] += 1
            if last["misses"] > 10:  # share is gone: leave the bar
                rumps.quit_application()
        else:
            last["misses"] = 0
        app.title = title_for(st)
        ls = (st or {}).get("lease") or {}
        info = (st or {}).get("info") or {}
        # rebuild only when something a menu item shows changed (rebuilding closes an open menu)
        key = None if st is None else (info.get("state"), ls.get("lease_id"), ls.get("status"), tuple(ls.get("assigned_layers") or ()), info.get("steps_served") // 10 * 10 if info.get("steps_served") else 0)
        if key != last["key"]:
            last["key"] = key
            rebuild(st)

    rumps.Timer(tick, 1).start()
    tick()
    app.run()


if __name__ == "__main__":
    main()
