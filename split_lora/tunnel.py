"""cloudflared quick tunnel: expose a local port as https://<random>.trycloudflare.com.

No account and no config: ``cloudflared tunnel --url http://localhost:PORT``.
The public URL shows up in cloudflared's log output (stderr); we parse it and
keep the process alive for as long as the stage runs.
"""

from __future__ import annotations

import atexit
import platform
import re
import shutil
import subprocess
import threading
import time

URL_RE = re.compile(r"https://[a-z0-9][a-z0-9-]*\.trycloudflare\.com")


class TunnelError(RuntimeError):
    pass


def install_hint() -> str:
    sysname = platform.system()
    if sysname == "Darwin":
        return "brew install cloudflared"
    if sysname == "Linux":
        return (
            "wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
            "-O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared   "
            "(or: sudo apt install cloudflared, after adding Cloudflare's apt repo)"
        )
    return "see https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"


def find_binary(binary: str = "cloudflared") -> str:
    path = shutil.which(binary)
    if path is None:
        raise TunnelError(f"`{binary}` not found on PATH. Install it: {install_hint()}")
    return path


def parse_url(line: str) -> str | None:
    m = URL_RE.search(line)
    return m.group(0) if m else None


class Tunnel:
    def __init__(self, port: int, binary: str = "cloudflared", timeout: float = 90.0):
        self.port = port
        self.binary = find_binary(binary)
        self.timeout = timeout
        self.proc: subprocess.Popen | None = None
        self.url: str | None = None
        self.log: list[str] = []

    def start(self) -> str:
        cmd = [self.binary, "tunnel", "--no-autoupdate", "--url", f"http://localhost:{self.port}"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        atexit.register(self.stop)
        found = threading.Event()

        def pump() -> None:
            assert self.proc and self.proc.stdout
            for line in self.proc.stdout:
                self.log.append(line.rstrip())
                del self.log[:-200]
                if self.url is None:
                    u = parse_url(line)
                    if u:
                        self.url = u
                        found.set()

        threading.Thread(target=pump, daemon=True).start()
        t0 = time.time()
        while not found.wait(0.5):
            if self.proc.poll() is not None:
                raise TunnelError("cloudflared exited early:\n" + "\n".join(self.log[-15:]))
            if time.time() - t0 > self.timeout:
                self.stop()
                raise TunnelError(f"no trycloudflare.com URL after {self.timeout:.0f}s (venue firewall blocking outbound 7844/443?). Last log lines:\n" + "\n".join(self.log[-15:]))
        return self.url  # type: ignore[return-value]

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
