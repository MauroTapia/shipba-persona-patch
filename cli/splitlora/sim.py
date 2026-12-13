"""Simulated stages, for testing the cluster without torch or a GPU.

Prints the same JSON lines as stage1_server.py / stage0_client.py, so the CLI path is identical.
Run with `--engine sim` on `splitlora train`.
"""

from __future__ import annotations

import argparse
import http.server
import json
import math
import random
import threading
import time
import urllib.request


def tail(port: int) -> None:
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # /health
            body = json.dumps({"ok": True, "sim": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("0.0.0.0", port), H)
    print(json.dumps({"listening": f"http://0.0.0.0:{srv.server_address[1]}", "backend": "sim"}), flush=True)
    srv.serve_forever()


def head(url: str, steps: int, delay: float) -> None:
    with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=10) as r:
        print(json.dumps({"stage1_health": json.loads(r.read())}), flush=True)
    rng = random.Random(0)
    for s in range(1, steps + 1):
        time.sleep(delay)
        loss = 2.4 * math.exp(-s / (steps / 2.5)) + 0.6 + rng.uniform(-0.03, 0.03)
        print(json.dumps({"step": s, "loss": round(loss, 4), "fwd_ms": 40, "rtt_ms": 120, "server_ms": 70, "bwd_ms": 55, "bytes_up": 1310720, "bytes_down": 2621440}), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("tail", "head"))
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--url")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--delay", type=float, default=0.4)
    a, _ = p.parse_known_args()
    if a.stage == "tail":
        tail(a.port)
    else:
        head(a.url, a.steps, a.delay)


if __name__ == "__main__":
    main()
