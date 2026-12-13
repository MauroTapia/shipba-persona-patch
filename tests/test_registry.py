"""Group registry (ADR-006): share announces itself, nodes/run/pull find it without typing addresses."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

from split_lora import config, registry
from split_lora.agent import ResourceAgent
from split_lora.pull import run_pull
from split_lora.ui import UI

TOKEN = "group-key-for-tests"


class FakeRegistry:
    """Same contract as web/api/pool.js, in memory."""

    def __init__(self):
        self.pools: dict[str, str] = {}
        self.nodes: dict[tuple[str, str], dict] = {}
        self.bodies: list[dict] = []
        reg = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def _body(self):
                n = int(self.headers.get("Content-Length") or 0)
                b = json.loads(self.rfile.read(n) or b"{}")
                reg.bodies.append(b)
                return b

            def _write_ok(self, b):
                h = hashlib.sha256(b["write_key"].encode()).hexdigest()
                reg.pools.setdefault(b["pool"], h)
                return reg.pools[b["pool"]] == h

            def do_GET(self):
                pool = parse_qs(urlsplit(self.path).query)["pool"][0]
                self._send(200, {"nodes": [n for (p, _), n in reg.nodes.items() if p == pool]})

            def do_POST(self):
                b = self._body()
                if not self._write_ok(b):
                    return self._send(403, {"error": "wrong write_key for this pool"})
                reg.nodes[(b["pool"], b["node"]["id"])] = b["node"]
                self._send(200, {"ok": True})

            def do_DELETE(self):
                b = self._body()
                if not self._write_ok(b):
                    return self._send(403, {"error": "wrong write_key for this pool"})
                reg.nodes.pop((b["pool"], b["node_id"]), None)
                self._send(200, {"ok": True})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/api/pool"

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def reg(monkeypatch, tmp_path):
    r = FakeRegistry()
    monkeypatch.setenv("AYNI_REGISTRY", r.url)
    monkeypatch.setenv("SPLIT_LORA_CONFIG", str(tmp_path / "coordinator.json"))
    monkeypatch.setenv("SPLIT_LORA_NO_NOTIFY", "1")
    config.save({"token": TOKEN, "name": "coord"})
    yield r
    r.close()


def _agent(name, **kw):
    return ResourceAgent(name, 8.0, "mlx", TOKEN, "127.0.0.1", 0, hw_mem_gb=16.0, notify_fn=lambda *a: None, **kw).start()


def _card(ag, nid, urls=None):
    return lambda: {"id": nid, "name": ag.name, "urls": urls or [ag.url()], "backend": "mlx", "max_mem_gb": ag.max_mem_gb,
                    "hw_mem_gb": 16.0, "state": ag.current_state(), "version": "t"}


def test_only_hashes_of_the_group_key_leave_the_machine(reg):
    ag = _agent("lender")
    try:
        ann = registry.Announcer(reg.url, TOKEN, _card(ag, "a" * 16), every=60).start()
        time.sleep(0.2)
        ann.stop()
    finally:
        ag.stop()
    sent = json.dumps(reg.bodies)
    assert TOKEN not in sent
    assert reg.bodies[0]["pool"] == hashlib.sha256(b"ayni/pool/v1:" + TOKEN.encode()).hexdigest()[:32]
    assert reg.bodies[0]["write_key"] != reg.bodies[0]["pool"]
    assert reg.nodes == {}  # stop() left the list


def test_another_key_cannot_overwrite_the_group(reg):
    registry.announce(reg.url, TOKEN, {"id": "b" * 16, "name": "x", "urls": ["http://x:1"], "backend": "mlx", "max_mem_gb": 1, "state": "idle"})
    with pytest.raises(registry.RegistryError, match="403"):
        # same pool id, different write key: what someone who only saw the pool id could try
        registry._call("POST", reg.url, {"pool": registry.pool_id(TOKEN), "write_key": "0" * 64, "node": {"id": "c" * 16}})


def test_lender_shows_up_by_itself_and_unreachable_ones_are_reported(reg):
    from split_lora.cli import _group_peers

    ag = _agent("mauro-mac")
    try:
        registry.Announcer(reg.url, TOKEN, _card(ag, "d" * 16), every=60).beat()
        # a machine announced on a network we cannot reach
        far = {"id": "e" * 16, "name": "far-away", "urls": ["http://127.0.0.1:9"], "backend": "mlx", "max_mem_gb": 4, "state": "idle"}
        registry.announce(reg.url, TOKEN, far)
        # this coordinator's own card is never a peer
        cfg = config.load()
        registry.announce(reg.url, TOKEN, {"id": registry.node_id(cfg, config.save), "name": "coord", "urls": ["http://127.0.0.1:8"], "backend": "mlx",
                                           "max_mem_gb": 4, "state": "idle"})
        peers, lost, err = _group_peers(TOKEN, [])
        assert err == "" and peers == [ag.url()]
        assert [c["name"] for c in lost] == ["far-away"]
        # saved-by-hand peers keep their place at the front and are not duplicated
        peers, _, _ = _group_peers(TOKEN, [ag.url()])
        assert peers == [ag.url()]
    finally:
        ag.stop()


def test_registry_down_falls_back_to_saved_peers(reg, monkeypatch):
    from split_lora.cli import _group_peers

    monkeypatch.setenv("AYNI_REGISTRY", "http://127.0.0.1:9/api/pool")
    peers, lost, err = _group_peers(TOKEN, ["http://saved:8788"])
    assert peers == ["http://saved:8788"] and lost == [] and "unreachable" in err
    monkeypatch.setenv("AYNI_REGISTRY", "off")
    assert _group_peers(TOKEN, ["http://saved:8788"]) == (["http://saved:8788"], [], "")


def test_pull_finds_the_lender_through_the_registry(reg):
    from split_lora.cli import _group_peers

    ag = _agent("mauro-mac", auto_approve=True)
    try:
        ann = registry.Announcer(reg.url, TOKEN, _card(ag, "f" * 16), every=60).start()
        time.sleep(0.2)
        peers, _, _ = _group_peers(TOKEN, [])  # nobody typed an address
        res = run_pull(peers, TOKEN, my_mem=8.0, toy=True, steps=1, approve_timeout=30, ready_timeout=30, poll_interval=0.05, ui=UI(plain=True))
        assert res["train"]["eval_after"] is not None and res["released"]
        ann.beat()
        assert next(iter(reg.nodes.values()))["state"] == "idle"  # the card follows the agent's state
        ann.stop()
    finally:
        ag.stop()
