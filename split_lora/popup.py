"""Native macOS approval dialog for ``split-lora share``.

``osascript`` (always on a Mac, no extra dependency) shows a dialog on top of every window:
what is being asked, a field with the GiB to give, and **Rechazar** / **Aceptar** buttons.
**Rechazar** is the default button, so Enter never gives memory away; the dialog gives up
(= rejects) after ``timeout_s``. It runs in a subprocess so the terminal, the Gadget or the
requester can settle the lease meanwhile; ``close()`` then dismisses it.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess

ACCEPT, REJECT = "Aceptar", "Rechazar"


def available() -> bool:
    return platform.system() == "Darwin" and shutil.which("osascript") is not None and not os.environ.get("SPLIT_LORA_NO_POPUP")


def _q(s: object) -> str:
    """AppleScript string literal."""
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def describe(lease: dict) -> str:
    who, gb = lease.get("requester", "?"), lease.get("requested_mem_gb", 0)
    parts = [f"{who} pide {gb:g} GiB de memoria para {lease.get('model', '?')} ({lease.get('job_type', '')})."]
    det = []
    if lease.get("proposed_layers"):
        a, b = lease["proposed_layers"]
        det.append(f"capas {a}:{b}")
    if lease.get("est_download_gb"):
        det.append(f"baja ~{lease['est_download_gb']:g} GB a disco")
    if lease.get("est_peak_gb"):
        det.append(f"pico estimado {lease['est_peak_gb']:g} GiB")
    if det:
        parts.append(" · ".join(det))
    parts.append("¿Cuántos GiB le das?")
    return "\n".join(parts)


def script(lease: dict, top: float, timeout_s: int) -> str:
    return (
        f"display dialog {_q(describe(lease))} with title {_q('Split-LoRA · pedido de memoria')} "
        f"default answer {_q(f'{top:g}')} buttons {{{_q(REJECT)}, {_q(ACCEPT)}}} default button {_q(REJECT)} "
        f"with icon caution giving up after {int(timeout_s)}"
    )


def parse_result(out: str, top: float) -> float | bool:
    """osascript output -> GiB to give, or False (rejected, gave up, closed, or unreadable)."""
    if not out or "gave up:true" in out:
        return False
    m = re.search(r"button returned:([^,]*)", out)
    if not m or m.group(1).strip() != ACCEPT:
        return False
    t = re.search(r"text returned:(.*?)(?:, gave up:|$)", out, re.S)
    if t is None:
        return top
    from .cli import parse_approval  # same rules as the terminal: a number or yes; anything else is a no

    ans = parse_approval(t.group(1), top)
    return ans if isinstance(ans, float) else False


class ApprovalPopup:
    def __init__(self, lease: dict, top: float, timeout_s: int = 120):
        self.top = top
        self.proc = subprocess.Popen(["osascript", "-e", script(lease, top, timeout_s)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def poll(self) -> float | bool | None:
        """None while open; then GiB or False."""
        if self.proc.poll() is None:
            return None
        out = self.proc.stdout.read() if self.proc.stdout else ""
        return parse_result(out, self.top)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
