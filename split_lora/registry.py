"""Group registry client (ADR-006, private section).

``ayni share`` announces this machine every ``EVERY_S`` seconds; ``ayni nodes`` / ``run`` / ``pull``
list the group from it, so nobody types addresses. The group is the shared key from ``ayni setup``:
only two hashes of it leave this machine (``pool_id`` to read, ``write_key`` to write).

The registry only says where machines are. Every published address still asks for the key
(``/agent/info``, ``/lease/*``, ``/step``), and if the registry is down everything keeps working
with addresses given by hand.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import urllib.error
import urllib.request
from typing import Any, Callable

DEFAULT_URL = "https://ayni-pitch.vercel.app/api/pool"
EVERY_S = 30.0


class RegistryError(RuntimeError):
    pass


def url(cfg: dict | None = None) -> str | None:
    """Registry endpoint: ``AYNI_REGISTRY`` env, else the config, else the default. ``off`` disables it."""
    v = os.environ.get("AYNI_REGISTRY")
    if v is None:
        v = (cfg or {}).get("registry", DEFAULT_URL)
    v = (v or "").strip()
    return None if v.lower() in ("", "off", "none", "0") else v.rstrip("/")


def pool_id(token: str) -> str:
    return hashlib.sha256(b"ayni/pool/v1:" + token.encode()).hexdigest()[:32]


def write_key(token: str) -> str:
    return hashlib.sha256(b"ayni/write/v1:" + token.encode()).hexdigest()


def node_id(cfg: dict, save: Callable[[dict], Any] | None = None) -> str:
    """Stable id of this machine in the registry (random, kept in the config)."""
    nid = cfg.get("node_id")
    if not nid:
        nid = cfg["node_id"] = secrets.token_hex(8)
        if save:
            save(cfg)
    return nid


def _call(method: str, endpoint: str, body: dict | None = None, timeout: float = 6.0) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(endpoint, data=data, method=method, headers={"Content-Type": "application/json", "User-Agent": "ayni-cli"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read()).get("error")
        except Exception:
            detail = None
        raise RegistryError(f"registry {exc.code}: {detail or exc.reason}") from None
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise RegistryError(f"registry unreachable: {getattr(exc, 'reason', exc)}") from None


def list_nodes(endpoint: str, token: str, timeout: float = 6.0) -> list[dict]:
    return list(_call("GET", f"{endpoint}?pool={pool_id(token)}", timeout=timeout).get("nodes") or [])


def announce(endpoint: str, token: str, node: dict, timeout: float = 6.0) -> None:
    _call("POST", endpoint, {"pool": pool_id(token), "write_key": write_key(token), "node": node}, timeout=timeout)


def leave(endpoint: str, token: str, nid: str, timeout: float = 4.0) -> None:
    _call("DELETE", endpoint, {"pool": pool_id(token), "write_key": write_key(token), "node_id": nid}, timeout=timeout)


class Announcer:
    """Background heartbeat: POST this machine's card every ``every`` seconds, DELETE it on ``stop()``.

    ``card()`` is called each time, so state and offered memory stay current. ``on_change(ok, err)``
    fires when the result flips (first success, failure, recovery)."""

    def __init__(self, endpoint: str, token: str, card: Callable[[], dict], every: float = EVERY_S, on_change: Callable[[bool, str], None] | None = None):
        self.endpoint, self.token, self.card, self.every, self.on_change = endpoint, token, card, every, on_change
        self._stop = threading.Event()
        self._ok: bool | None = None
        self.last_error = ""
        self.thread = threading.Thread(target=self._run, daemon=True, name="ayni-registry")

    def start(self) -> "Announcer":
        self.thread.start()
        return self

    def beat(self) -> bool:
        try:
            announce(self.endpoint, self.token, self.card())
            ok, err = True, ""
        except Exception as exc:  # never let the registry take `share` down
            ok, err = False, str(exc)
        self.last_error = err
        if ok != self._ok and self.on_change:
            self.on_change(ok, err)
        self._ok = ok
        return ok

    def _run(self) -> None:
        while not self._stop.is_set():
            self.beat()
            self._stop.wait(self.every)

    def stop(self) -> None:
        self._stop.set()
        try:
            leave(self.endpoint, self.token, self.card()["id"])
        except Exception:
            pass
