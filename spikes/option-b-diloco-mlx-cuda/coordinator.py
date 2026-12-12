"""LoRA-DiLoCo coordinator.

Stdlib ``ThreadingHTTPServer`` plus NumPy. No FastAPI, so the same file
runs on a Mac, a Kaggle notebook, or CI.

    GET  /status          live JSON dashboard
    GET  /weights         canonical LoRA weights (JSON+base64 npz, or raw npz)
    POST /init            set the global LoRA and reset the outer step
    POST /submit_delta    one worker pseudo-gradient Δθ_i = θ_base - θ_local

Sync mode applies the outer Nesterov step only when ``quorum`` distinct
workers have submitted a delta for the current step (throughput-weighted).
Async mode applies on every submission so a fast T4 is not blocked by a
Mac; stale deltas are scaled by ``1 / (1 + λ σ)``.

The POST returns immediately. Workers poll ``/status``. A long-poll inside
the POST gets cut by cloudflared and by Kaggle.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from outer_opt import OuterOptError, aggregate_deltas, nesterov_update
from tensor_bridge import (
    BridgeError,
    dumps_b64,
    dumps_state,
    loads_b64,
    loads_state,
    state_sha256,
)


class CoordinatorError(Exception):
    def __init__(self, status: int, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


class Coordinator:
    def __init__(
        self,
        mode: str = "sync",
        quorum: int = 2,
        outer_lr: float = 0.7,
        outer_momentum: float = 0.9,
        staleness_coef: float = 1.0,
        async_buffer: int = 1,
    ) -> None:
        if mode not in ("sync", "async"):
            raise ValueError(f"mode must be sync or async, got {mode}")
        if quorum < 1:
            raise ValueError("quorum must be >= 1")
        if async_buffer < 1:
            raise ValueError("async_buffer must be >= 1")
        self.mode = mode
        self.quorum = int(quorum)
        self.outer_lr = float(outer_lr)
        self.outer_momentum = float(outer_momentum)
        self.staleness_coef = float(staleness_coef)
        self.async_buffer_size = int(async_buffer)
        self._lock = threading.Lock()
        self.theta: dict[str, np.ndarray] | None = None
        self.velocity: dict[str, np.ndarray] = {}
        self.step = 0
        self.pending: dict[str, dict[str, Any]] = {}
        self.async_buffer: dict[str, dict[str, Any]] = {}
        self.workers: dict[str, dict[str, Any]] = {}
        self.history: list[dict[str, Any]] = []
        self.snapshots: list[dict[str, np.ndarray]] = []
        self.last_aggregate: dict[str, Any] | None = None
        self.t0 = time.time()

    def init_weights(self, state: Mapping[str, np.ndarray]) -> dict[str, Any]:
        public = _as_public_state(state)
        with self._lock:
            self.theta = public
            self.velocity = {}
            self.step = 0
            self.pending.clear()
            self.async_buffer.clear()
            self.history.clear()
            self.snapshots = [self._copy_theta()]
            self.last_aggregate = None
            self.t0 = time.time()
            return {"ok": True, "outer_step": self.step, "sha256": state_sha256(self.theta), "keys": sorted(self.theta)}

    def status(self) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            workers = []
            for record in self.workers.values():
                workers.append(
                    {
                        "worker_id": record["worker_id"],
                        "backend": record["backend"],
                        "runtime": record["runtime"],
                        "tokens_per_sec": record["tokens_per_sec"],
                        "throughput_unit": record["throughput_unit"],
                        "latest_loss": record["latest_loss"],
                        "local_steps": record["local_steps"],
                        "last_base_step": record["last_base_step"],
                        "submissions": record["submissions"],
                        "last_seen_sec_ago": round(now - record["last_seen"], 3),
                    }
                )
            workers.sort(key=lambda item: item["worker_id"])
            param_bytes = 0 if self.theta is None else int(sum(v.nbytes for v in self.theta.values()))
            return {
                "ok": True,
                "initialized": self.theta is not None,
                "outer_step": self.step,
                "mode": self.mode,
                "quorum": self.quorum,
                "outer_lr": self.outer_lr,
                "outer_momentum": self.outer_momentum,
                "staleness_coef": self.staleness_coef,
                "async_buffer": self.async_buffer_size,
                "elapsed_sec": round(now - self.t0, 3),
                "pending_workers": sorted(self.pending if self.mode == "sync" else self.async_buffer),
                "workers": workers,
                "param_bytes": param_bytes,
                "weights_sha256": None if self.theta is None else state_sha256(self.theta),
                "last_aggregate": self.last_aggregate,
                "history": list(self.history),
            }

    def weights(self) -> tuple[dict[str, np.ndarray], int, str]:
        with self._lock:
            if self.theta is None:
                raise CoordinatorError(409, "not_initialized")
            public = self._copy_theta()
            return public, self.step, state_sha256(public)

    def submit(self, meta: Mapping[str, Any], delta: Mapping[str, np.ndarray]) -> dict[str, Any]:
        with self._lock:
            if self.theta is None:
                raise CoordinatorError(409, "not_initialized")
            worker_id = str(meta["worker_id"])
            if not worker_id:
                raise CoordinatorError(400, "missing_worker_id")
            base_step = int(meta["base_step"])
            if base_step < 0:
                raise CoordinatorError(400, "bad_base_step")
            if base_step > self.step:
                raise CoordinatorError(400, "base_step_in_future")
            public_delta = _as_public_state(delta)
            self._check_delta(public_delta)
            self._touch_worker(meta)
            submission = {
                "worker_id": worker_id,
                "delta": public_delta,
                "throughput": float(meta["throughput"]),
                "staleness": 0,
                "backend": str(meta.get("backend", "")),
            }
            if self.mode == "sync":
                return self._submit_sync(base_step, submission)
            return self._submit_async(base_step, submission)

    def _submit_sync(self, base_step: int, submission: dict[str, Any]) -> dict[str, Any]:
        if base_step != self.step:
            return self._reply(applied=False, reason="stale", extra={"base_step": base_step})
        self.pending[submission["worker_id"]] = submission
        if len(self.pending) < self.quorum:
            return self._reply(
                applied=False,
                reason="waiting_for_quorum",
                extra={"pending": len(self.pending), "quorum": self.quorum},
            )
        self._apply(list(self.pending.values()), scale_freshness=False)
        self.pending.clear()
        return self._reply(applied=True, reason="quorum")

    def _submit_async(self, base_step: int, submission: dict[str, Any]) -> dict[str, Any]:
        submission["staleness"] = self.step - base_step
        self.async_buffer[submission["worker_id"]] = submission
        # Buffer size 1 (the default) applies inside this request, so the
        # caller is never parked behind a slower worker.
        if len(self.async_buffer) < self.async_buffer_size:
            return self._reply(
                applied=False,
                reason="waiting_for_async_buffer",
                extra={"pending": len(self.async_buffer), "async_buffer": self.async_buffer_size},
            )
        batch = list(self.async_buffer.values())
        self.async_buffer.clear()
        self._apply(batch, scale_freshness=True)
        return self._reply(applied=True, reason="async", extra={"staleness": submission["staleness"]})

    def _apply(self, submissions: list[dict[str, Any]], scale_freshness: bool) -> None:
        assert self.theta is not None
        try:
            averaged, info = aggregate_deltas(
                [item["delta"] for item in submissions],
                [item["throughput"] for item in submissions],
                [int(item.get("staleness", 0)) for item in submissions],
                staleness_coef=self.staleness_coef,
                scale_by_freshness=scale_freshness,
            )
            new_theta, new_velocity = nesterov_update(
                self.theta,
                self.velocity,
                averaged,
                lr=self.outer_lr,
                momentum=self.outer_momentum,
            )
        except OuterOptError as exc:
            raise CoordinatorError(400, str(exc)) from exc
        self.theta = {key: np.array(value, dtype=np.float32, copy=True) for key, value in new_theta.items()}
        self.velocity = new_velocity
        self.step += 1
        worker_ids = [item["worker_id"] for item in submissions]
        self.last_aggregate = {
            "n": info["n"],
            "worker_ids": worker_ids,
            "weights": info["weights"],
            "freshness_scale": info["freshness_scale"],
            "stalenesses": info["stalenesses"],
        }
        self.history.append(
            {
                "outer_step": self.step,
                "elapsed_sec": round(time.time() - self.t0, 4),
                "n_contributors": len(submissions),
                "worker_ids": worker_ids,
                "weights": info["weights"],
                "freshness_scale": info["freshness_scale"],
            }
        )
        self.snapshots.append(self._copy_theta())

    def _check_delta(self, delta: Mapping[str, np.ndarray]) -> None:
        assert self.theta is not None
        if set(delta) != set(self.theta):
            missing = sorted(set(self.theta) - set(delta))
            extra = sorted(set(delta) - set(self.theta))
            raise CoordinatorError(400, f"key_mismatch missing={missing} extra={extra}")
        for key, value in delta.items():
            if value.shape != self.theta[key].shape:
                raise CoordinatorError(400, f"shape_mismatch {key}: got {value.shape} expected {self.theta[key].shape}")

    def _touch_worker(self, meta: Mapping[str, Any]) -> None:
        worker_id = str(meta["worker_id"])
        previous = self.workers.get(worker_id, {})
        throughput = float(meta["throughput"])
        self.workers[worker_id] = {
            "worker_id": worker_id,
            "backend": str(meta.get("backend", "unknown")),
            "runtime": str(meta.get("runtime", "")),
            "tokens_per_sec": float(meta.get("tokens_per_sec", throughput)),
            "throughput_unit": str(meta.get("throughput_unit", "tokens")),
            "latest_loss": float(meta.get("local_loss", float("nan"))),
            "local_steps": int(meta.get("local_steps", 0)),
            "last_base_step": int(meta["base_step"]),
            "submissions": int(previous.get("submissions", 0)) + 1,
            "last_seen": time.time(),
        }

    def _copy_theta(self) -> dict[str, np.ndarray]:
        assert self.theta is not None
        return {key: np.array(value, dtype=np.float32, copy=True) for key, value in self.theta.items()}

    def _reply(self, *, applied: bool, reason: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "accepted": True,
            "applied": applied,
            "outer_step": self.step,
            "reason": reason,
        }
        if extra:
            body.update(extra)
        return body


def _as_public_state(state: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    if not state:
        raise CoordinatorError(400, "empty_state")
    out: dict[str, np.ndarray] = {}
    for key, value in state.items():
        arr = np.asarray(value)
        if arr.ndim != 2:
            raise CoordinatorError(400, f"expected_matrix {key}")
        if not np.isfinite(arr).all():
            raise CoordinatorError(400, f"non_finite {key}")
        out[str(key)] = np.ascontiguousarray(arr, dtype=np.float32)
    return out


def _read_json(raw: bytes) -> dict[str, Any]:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise CoordinatorError(400, f"bad_json: {exc}") from exc
    if not isinstance(payload, dict):
        raise CoordinatorError(400, "json_object_required")
    return payload


def _delta_from_json(payload: Mapping[str, Any]) -> dict[str, np.ndarray]:
    fmt = payload.get("format", "npz-b64")
    try:
        if fmt == "npz-b64":
            return loads_b64(str(payload["delta_b64"]))
        if fmt == "safetensors-b64":
            import base64

            from tensor_bridge import loads_safetensors

            return loads_safetensors(base64.b64decode(str(payload["delta_b64"])))
    except (KeyError, BridgeError) as exc:
        raise CoordinatorError(400, str(exc)) from exc
    raise CoordinatorError(400, f"unknown_format {fmt}")


def _state_from_json(payload: Mapping[str, Any], field: str) -> dict[str, np.ndarray]:
    fmt = payload.get("format", "npz-b64")
    try:
        if fmt == "npz-b64":
            return loads_b64(str(payload[field]))
    except (KeyError, BridgeError) as exc:
        raise CoordinatorError(400, str(exc)) from exc
    raise CoordinatorError(400, f"unknown_format {fmt}")


def _meta_from_headers(headers: Any) -> dict[str, Any]:
    def need(name: str) -> str:
        value = headers.get(name)
        if value is None:
            raise CoordinatorError(400, f"missing_header {name}")
        return value

    throughput = float(need("X-Throughput"))
    return {
        "worker_id": need("X-Worker-Id"),
        "backend": headers.get("X-Backend", "unknown"),
        "runtime": headers.get("X-Runtime", ""),
        "base_step": int(need("X-Base-Step")),
        "local_steps": int(need("X-Local-Steps")),
        "local_loss": float(need("X-Local-Loss")),
        "throughput": throughput,
        "tokens_per_sec": throughput,
        "throughput_unit": headers.get("X-Throughput-Unit", "tokens"),
    }


class CoordinatorHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        if getattr(self.server, "quiet", False):
            return
        super().log_message(fmt, *args)

    @property
    def coord(self) -> Coordinator:
        return self.server.coordinator  # type: ignore[attr-defined]

    def do_GET(self) -> None:
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/health":
                self._send_json(200, {"ok": True})
                return
            if path == "/":
                self._send_bytes(200, _dashboard_html().encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/status":
                self._send_json(200, self.coord.status())
                return
            if path == "/weights":
                query = parse_qs(parsed.query)
                fmt = (query.get("format") or ["json"])[0]
                state, step, digest = self.coord.weights()
                if fmt == "npz":
                    blob = dumps_state(state, dtype="float32")
                    self._send_bytes(
                        200,
                        blob,
                        "application/octet-stream",
                        extra={"X-Outer-Step": str(step), "X-Weights-Sha256": digest},
                    )
                    return
                self._send_json(
                    200,
                    {
                        "outer_step": step,
                        "sha256": digest,
                        "format": "npz-b64",
                        "dtype": "float32",
                        "keys": sorted(state),
                        "weights_b64": dumps_b64(state),
                    },
                )
                return
            self._send_json(404, {"error": "not_found"})
        except CoordinatorError as exc:
            self._send_json(exc.status, {"error": exc.reason})

    def do_POST(self) -> None:
        try:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b""
            if parsed.path == "/init":
                payload = _read_json(raw)
                state = _state_from_json(payload, "weights_b64")
                self._send_json(200, self.coord.init_weights(state))
                return
            if parsed.path == "/submit_delta":
                content_type = self.headers.get("Content-Type", "")
                if content_type.startswith("application/octet-stream"):
                    try:
                        delta = loads_state(raw)
                    except BridgeError as exc:
                        raise CoordinatorError(400, str(exc)) from exc
                    meta = _meta_from_headers(self.headers)
                else:
                    payload = _read_json(raw)
                    delta = _delta_from_json(payload)
                    try:
                        throughput = payload.get("throughput", payload.get("tokens_per_sec"))
                        if throughput is None:
                            raise CoordinatorError(400, "missing_throughput")
                        meta = {
                            "worker_id": payload["worker_id"],
                            "backend": payload.get("backend", "unknown"),
                            "runtime": payload.get("runtime", ""),
                            "base_step": payload["base_step"],
                            "local_steps": payload.get("local_steps", 0),
                            "local_loss": payload.get("local_loss", float("nan")),
                            "throughput": throughput,
                            "tokens_per_sec": payload.get("tokens_per_sec", throughput),
                            "throughput_unit": payload.get("throughput_unit", "tokens"),
                        }
                    except KeyError as exc:
                        raise CoordinatorError(400, f"missing_field {exc}") from exc
                self._send_json(200, self.coord.submit(meta, delta))
                return
            self._send_json(404, {"error": "not_found"})
        except CoordinatorError as exc:
            self._send_json(exc.status, {"error": exc.reason})

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._send_bytes(code, body, "application/json")

    def _send_bytes(self, code: int, body: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if extra:
            for key, value in extra.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)


class CoordinatorHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    coordinator: Coordinator
    quiet: bool


def serve_in_thread(
    coord: Coordinator,
    host: str = "127.0.0.1",
    port: int = 0,
    quiet: bool = True,
) -> tuple[str, Any]:
    httpd = CoordinatorHTTPServer((host, port), CoordinatorHandler)
    httpd.coordinator = coord
    httpd.quiet = quiet
    thread = threading.Thread(target=httpd.serve_forever, name="diloco-coordinator", daemon=True)
    thread.start()
    bound_host, bound_port = httpd.server_address[:2]
    url = f"http://{bound_host}:{bound_port}"

    def shutdown() -> None:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)

    return url, shutdown


def serve_forever(coord: Coordinator, host: str, port: int, quiet: bool = False) -> None:
    httpd = CoordinatorHTTPServer((host, port), CoordinatorHandler)
    httpd.coordinator = coord
    httpd.quiet = quiet
    print(f"LoRA-DiLoCo coordinator on http://{host}:{port} mode={coord.mode} quorum={coord.quorum}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down", flush=True)
    finally:
        httpd.server_close()


def _dashboard_html() -> str:
    # Worker ids are escaped on render in the browser via textContent.
    return """<!doctype html>
<html lang="es">
<meta charset="utf-8">
<title>LoRA-DiLoCo</title>
<style>
  body { margin: 0; background: #10140f; color: #e7f0df; font: 16px/1.4 ui-monospace, monospace; }
  main { max-width: 880px; margin: 0 auto; padding: 28px 20px 48px; }
  h1 { font-size: 15px; letter-spacing: 0.14em; text-transform: uppercase; color: #9fb396; font-weight: 600; }
  .step { font-size: 84px; line-height: 0.95; margin: 8px 0 4px; }
  .sub { color: #9fb396; margin-bottom: 22px; }
  table { width: 100%; border-collapse: collapse; }
  th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid #243024; }
  th { color: #9fb396; font-weight: 600; font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; }
  .err { color: #ffb4a8; }
</style>
<main>
  <h1>Heterogeneous LoRA-DiLoCo</h1>
  <div class="step" id="step">–</div>
  <div class="sub" id="sub">conectando…</div>
  <table>
    <thead><tr><th>worker</th><th>backend</th><th>loss</th><th>throughput</th><th>base</th><th>hace</th></tr></thead>
    <tbody id="rows"></tbody>
  </table>
</main>
<script>
async function tick() {
  try {
    const res = await fetch("/status");
    const s = await res.json();
    document.getElementById("step").textContent = s.outer_step;
    const agg = s.last_aggregate ? " · último promedio n=" + s.last_aggregate.n : "";
    document.getElementById("sub").textContent =
      s.mode + "  ·  quorum " + s.quorum + "  ·  " + s.elapsed_sec + "s  ·  " +
      (s.weights_sha256 ? s.weights_sha256.slice(0, 12) : "sin pesos") + agg;
    const body = document.getElementById("rows");
    body.replaceChildren();
    for (const w of s.workers) {
      const tr = document.createElement("tr");
      const cells = [
        w.worker_id,
        w.backend + (w.runtime ? " / " + w.runtime : ""),
        Number(w.latest_loss).toFixed(4),
        Number(w.tokens_per_sec).toFixed(1) + " " + w.throughput_unit + "/s",
        String(w.last_base_step),
        w.last_seen_sec_ago + "s",
      ];
      for (const text of cells) {
        const td = document.createElement("td");
        td.textContent = text;
        tr.appendChild(td);
      }
      body.appendChild(tr);
    }
  } catch (err) {
    document.getElementById("sub").textContent = String(err);
    document.getElementById("sub").className = "sub err";
  }
}
tick();
setInterval(tick, 1000);
</script>
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Heterogeneous LoRA-DiLoCo coordinator")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mode", choices=("sync", "async"), default="sync")
    parser.add_argument("--quorum", type=int, default=2)
    parser.add_argument("--outer-lr", type=float, default=0.7)
    parser.add_argument("--outer-momentum", type=float, default=0.9)
    parser.add_argument("--staleness-coef", type=float, default=1.0)
    parser.add_argument("--async-buffer", type=int, default=1)
    parser.add_argument(
        "--init",
        choices=("none", "synthetic"),
        default="none",
        help="synthetic loads the shared tiny LoRA task before serving",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    coord = Coordinator(
        mode=args.mode,
        quorum=args.quorum,
        outer_lr=args.outer_lr,
        outer_momentum=args.outer_momentum,
        staleness_coef=args.staleness_coef,
        async_buffer=args.async_buffer,
    )
    if args.init == "synthetic":
        from synthetic_task import build_task

        task = build_task()
        info = coord.init_weights(task["init"])  # type: ignore[arg-type]
        print(f"initialized synthetic LoRA at outer step {info['outer_step']} sha={info['sha256'][:12]}", flush=True)
    serve_forever(coord, args.host, args.port, quiet=args.quiet)


if __name__ == "__main__":
    main()
