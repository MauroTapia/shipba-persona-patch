"""HTTP client for the DiLoCo coordinator. Stdlib only, with retries.

Kaggle and a coworking network drop the occasional request. Retry the
connection, not a 4xx: a 400 means the payload is wrong and will be wrong
again.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

import numpy as np

from tensor_bridge import dumps_b64, loads_b64, loads_state


class CoordinatorRPCError(RuntimeError):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"coordinator HTTP {status}: {body}")
        self.status = status
        self.body = body


def _request(
    method: str,
    url: str,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
    retries: int = 8,
) -> tuple[int, dict[str, str], bytes]:
    last: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                header_map = {key.lower(): value for key, value in resp.headers.items()}
                return resp.status, header_map, resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read()
            header_map = {key.lower(): value for key, value in exc.headers.items()}
            return exc.code, header_map, body
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
            time.sleep(0.05 * (attempt + 1))
    raise CoordinatorRPCError(0, f"connection failed after {retries} tries: {last}")


def _json_body(status: int, raw: bytes) -> dict[str, Any]:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise CoordinatorRPCError(status, raw[:200].decode("utf-8", "replace")) from exc
    if status >= 400:
        raise CoordinatorRPCError(status, json.dumps(payload))
    return payload


class CoordinatorClient:
    def __init__(self, base_url: str, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def status(self) -> dict[str, Any]:
        status, _, raw = _request("GET", f"{self.base_url}/status", timeout=self.timeout)
        return _json_body(status, raw)

    def init_weights(self, state: Mapping[str, np.ndarray]) -> dict[str, Any]:
        body = json.dumps({"format": "npz-b64", "weights_b64": dumps_b64(state)}).encode("utf-8")
        status, _, raw = _request(
            "POST",
            f"{self.base_url}/init",
            data=body,
            headers={"Content-Type": "application/json"},
            timeout=self.timeout,
        )
        return _json_body(status, raw)

    def pull_weights(self) -> tuple[dict[str, np.ndarray], int, str]:
        status, _, raw = _request("GET", f"{self.base_url}/weights", timeout=self.timeout)
        payload = _json_body(status, raw)
        state = loads_b64(payload["weights_b64"])
        return state, int(payload["outer_step"]), str(payload["sha256"])

    def pull_weights_npz(self) -> tuple[dict[str, np.ndarray], int, str]:
        status, headers, raw = _request("GET", f"{self.base_url}/weights?format=npz", timeout=self.timeout)
        if status >= 400:
            raise CoordinatorRPCError(status, raw[:200].decode("utf-8", "replace"))
        state = loads_state(raw)
        step = int(headers.get("x-outer-step", "0"))
        digest = headers.get("x-weights-sha256", "")
        return state, step, digest

    def submit_delta(
        self,
        delta: Mapping[str, np.ndarray],
        *,
        worker_id: str,
        backend: str,
        runtime: str,
        base_step: int,
        local_steps: int,
        local_loss: float,
        throughput: float,
        throughput_unit: str,
    ) -> dict[str, Any]:
        body = {
            "worker_id": worker_id,
            "backend": backend,
            "runtime": runtime,
            "base_step": int(base_step),
            "local_steps": int(local_steps),
            "local_loss": float(local_loss),
            "throughput": float(throughput),
            "tokens_per_sec": float(throughput),
            "throughput_unit": throughput_unit,
            "format": "npz-b64",
            "delta_b64": dumps_b64(delta),
        }
        raw_body = json.dumps(body).encode("utf-8")
        status, _, raw = _request(
            "POST",
            f"{self.base_url}/submit_delta",
            data=raw_body,
            headers={"Content-Type": "application/json"},
            timeout=self.timeout,
        )
        return _json_body(status, raw)

    def wait_until_step(self, after_step: int, timeout: float) -> dict[str, Any]:
        """Block until ``outer_step > after_step``.

        In sync mode the first worker to submit waits here for the quorum.
        In async mode its own POST already advanced the step, so this returns
        on the first poll. The POST itself never long-polls: cloudflared and
        Kaggle will cut a request that sits open for tens of seconds.
        """
        deadline = time.time() + timeout
        last: dict[str, Any] | None = None
        while time.time() < deadline:
            last = self.status()
            if int(last["outer_step"]) > after_step:
                return last
            time.sleep(0.02)
        raise TimeoutError(f"timed out waiting for outer step > {after_step}; last status={last}")
