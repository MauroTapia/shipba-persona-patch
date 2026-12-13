"""Planner, resource agent (lease lifecycle + Gadget) and the resource-pull flow. CPU, localhost HTTP only."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from split_lora import planner
from split_lora.agent import ResourceAgent
from split_lora.planner import QWEN38_27B, TOY, NodeSpec, PlanError, parse_mem, parse_nodes, plan_slices
from split_lora.pull import PullError, run_pull
from split_lora.ui import UI

TOKEN = "agent-test-token"


# ----------------------------------------------------------------------------- helpers
def http(method: str, url: str, body: dict | None = None, token: str | None = TOKEN, headers: dict | None = None, timeout: float = 10):
    h = {"Content-Type": "application/json", **(headers or {})}
    if token is not None:
        h["Authorization"] = f"Bearer {token}"
    data = json.dumps(body).encode() if body is not None else (b"" if method == "POST" else None)
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            ctype = r.headers.get("Content-Type", "")
            return r.status, (json.loads(raw) if "json" in ctype else raw.decode())
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw.decode(errors="replace")


def wait_for(pred, timeout: float = 30.0, interval: float = 0.02):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(interval)
    raise TimeoutError("condition not met")


@pytest.fixture
def agents():
    made: list[ResourceAgent] = []

    def make(name="peer", max_mem=8.0, backend="mlx", **kw):
        ag = ResourceAgent(name, max_mem, backend, TOKEN, "127.0.0.1", 0, hw_mem_gb=16.0, notify_fn=lambda *a: None, **kw).start()
        made.append(ag)
        return ag

    yield make
    for ag in made:
        ag.stop()


# ----------------------------------------------------------------------------- planner
def _check_cover(p, L):
    assert p.stages[0].layers[0] == 0 and p.stages[-1].layers[1] == L
    for x, y in zip(p.stages, p.stages[1:]):
        assert x.layers[1] == y.layers[0]
    assert all(s.n_layers >= 1 for s in p.stages)
    assert sum(s.n_layers for s in p.stages) == L


def test_plan_three_nodes_heterogeneous():
    nodes = parse_nodes("smoke:8G:mlx,mauro:8G:mlx,kaggle:24G:cuda")
    p = plan_slices(QWEN38_27B, nodes)
    _check_cover(p, 64)
    assert p.fits, p.diagnostic()
    s0, s1, s2 = p.stages
    assert s2.n_layers > s1.n_layers and s2.n_layers > s0.n_layers  # the 24G node takes the most
    # same budget and backend, but stage 0 also holds the embedding -> fewer layers than the middle node
    assert s0.n_layers < s1.n_layers
    # last stage: fewer layers than a split proportional to memory that ignored norm + lm_head
    naive = [(n.mem_gb - QWEN38_27B.runtime_gib[n.backend]) / QWEN38_27B.per_layer_gib(n.backend) for n in nodes]
    naive_last = 64 * naive[2] / sum(naive)
    naive_first = 64 * naive[0] / sum(naive)
    assert s2.n_layers < naive_last
    assert s0.n_layers < naive_first + 0.5  # rounding aside, embedding never earns stage 0 extra layers
    assert all(s.est_peak_gb <= s.mem_budget_gb for s in p.stages)
    assert s0.est_download_gb > s0.n_layers * QWEN38_27B.layer_dl_gb["mlx"]  # embedding is downloaded too
    assert [s.backend for s in p.stages] == ["mlx", "mlx", "cuda"]


def test_plan_two_nodes_and_endpoint_overheads():
    p = plan_slices(QWEN38_27B, parse_nodes("mac:16G:mlx,kaggle:24GB:cuda"))
    _check_cover(p, 64)
    assert p.fits and p.stages[1].n_layers > p.stages[0].n_layers
    # three identical nodes: the middle one carries neither embedding nor lm_head -> the most layers
    q = plan_slices(QWEN38_27B, parse_nodes("a:12,b:12,c:12"))
    _check_cover(q, 64)
    a, b, c = (s.n_layers for s in q.stages)
    assert b > a and b > c
    # a reproducible cut in the venue: matches the hand-picked 0:21 | 21:42 | 42:64 downloads
    f = plan_slices(QWEN38_27B, parse_nodes("a:12:mlx,b:12:mlx,c:24:cuda"), cuts=[21, 42])
    assert [s.layers for s in f.stages] == [(0, 21), (21, 42), (42, 64)]
    assert abs(f.stages[0].est_download_gb - 5.213) < 0.01 and abs(f.stages[1].est_download_gb - 4.498) < 0.01
    with pytest.raises(PlanError):
        plan_slices(QWEN38_27B, parse_nodes("a:12,b:12"), cuts=[70])


def test_plan_oom_diagnostic():
    p = plan_slices(QWEN38_27B, parse_nodes("a:6:mlx,b:6:mlx"))
    _check_cover(p, 64)
    assert not p.fits and p.missing_gb > 0
    assert abs(p.missing_gb - sum(s.est_peak_gb - s.mem_budget_gb for s in p.stages if not s.fits)) < 0.02
    d = p.diagnostic()
    assert "OOM" in d and "'a'" in d and "'b'" in d and "missing" in d and f"{p.missing_gb:.2f}" in d
    with pytest.raises(PlanError) as ei:
        planner.plan_or_raise(QWEN38_27B, parse_nodes("a:6:mlx,b:6:mlx"))
    assert ei.value.plan is not None and not ei.value.plan.fits
    # one node too small, the other fine: only the small one is flagged
    p2 = plan_slices(QWEN38_27B, [NodeSpec("tiny", 2.0, "mlx"), NodeSpec("big", 40.0, "cuda")])
    assert not p2.stages[0].fits and p2.stages[1].fits and p2.stages[0].n_layers == 1


def test_plan_toy_preset_and_parsing():
    p = plan_slices(TOY, parse_nodes("a:8,b:8,c:8"))
    _check_cover(p, 6)
    assert [s.n_layers for s in p.stages] == [2, 2, 2] and p.fits
    q = plan_slices(TOY, parse_nodes("a:8,b:2.5,c:8"))
    _check_cover(q, 6)
    assert q.stages[1].n_layers == 1
    with pytest.raises(PlanError):
        plan_slices(TOY, parse_nodes(",".join(f"n{i}:8" for i in range(7))))  # more nodes than layers
    assert planner.resolve_model_spec("toy") is TOY and planner.resolve_model_spec(None, toy=True) is TOY
    assert planner.resolve_model_spec("mlx-community/Qwen3.8-27B-4bit") is QWEN38_27B
    assert planner.resolve_model_spec("Qwen/Qwen3.8-27B") is QWEN38_27B
    with pytest.raises(PlanError, match="no memory numbers"):  # was: silently planned with the 27B's 64 layers
        planner.resolve_model_spec("someone/unknown-model")
    assert [parse_mem(x) for x in ("8", "8G", "8GB", "8gib", " 7.5g ", 6)] == [8, 8, 8, 8, 7.5, 6]
    with pytest.raises(PlanError):
        parse_mem("lots")
    n = parse_nodes("smoke:8G:mlx, kaggle:24GB:torch, 4, mauro:6")
    assert [(x.name, x.mem_gb, x.backend) for x in n] == [("smoke", 8, "mlx"), ("kaggle", 24, "cuda"), ("node2", 4, "mlx"), ("mauro", 6, "mlx")]
    with pytest.raises(PlanError):
        parse_nodes("a:8:tpu")
    assert planner.parse_cuts("21,42") == [21, 42]


def test_cli_plan_json_and_oom_exit():
    exe = [sys.executable, "-m", "split_lora.cli", "plan"]
    r = subprocess.run(exe + ["--model", "qwen3.8-27b", "--nodes", "smoke:8G:mlx,mauro:8G:mlx,kaggle:24G:cuda", "--json"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["fits"] and d["n_layers"] == 64 and len(d["stages"]) == 3
    assert d["stages"][0]["layers"][0] == 0 and d["stages"][-1]["layers"][1] == 64
    r2 = subprocess.run(exe + ["--nodes", "a:6,b:6", "--plain"], capture_output=True, text=True, timeout=60)
    assert r2.returncode == 1 and "OOM" in r2.stderr and "missing" in r2.stderr and "Layers" in r2.stdout and "Peak" in r2.stdout


# ----------------------------------------------------------------------------- agent
def test_agent_lifecycle_approve_commit_revoke(agents):
    ag = agents("mauro-mac", max_mem=8.0)
    u = ag.url()
    code, info = http("GET", u + "/agent/info")
    assert code == 200 and info["state"] == "idle" and info["lease"] is None and info["max_mem_gb"] == 8.0
    assert set(info) >= {"name", "backend", "hw_mem_gb", "max_mem_gb", "state", "lease", "steps_served", "version"}
    assert http("GET", u + "/health")[0] == 503  # nothing mounted yet
    code, st = http("POST", u + "/lease/request", {"lease_id": "L1", "requester": "smoke", "model": "toy", "requested_mem_gb": 6, "proposed_layers": [2, 4], "job_type": "train", "toy": True})
    assert code == 200 and st["status"] == "pending"
    assert http("GET", u + "/agent/info")[1]["state"] == "pending_approval"
    # the Gadget (loopback, no token) sees the request and the user lowers the slider to 3.5 GB
    code, local = http("GET", u + "/local/state", token=None)
    assert code == 200 and local["lease"]["status"] == "pending" and local["info"]["lease"]["requester"] == "smoke"
    code, st = http("POST", u + "/local/approve", {"lease_id": "L1", "granted_mem_gb": 3.5}, token=None)
    assert code == 200 and st["status"] == "approved" and st["granted_mem_gb"] == 3.5
    # commit: stage 1 of a toy chain, last stage
    code, st = http("POST", u + "/lease/commit", {"lease_id": "L1", "stage": 1, "layers": "3:6", "last": True, "toy": True, "wire": "fp32"})
    assert code == 200 and st["status"] in ("fetching", "ready")
    st = wait_for(lambda: (s := http("GET", u + "/lease/status?lease_id=L1")[1])["ready"] and s)
    assert st["assigned_layers"] == [3, 6] and st["stage"] == 1 and st["fetch_progress"] == 1.0
    code, h = http("GET", u + "/health")  # the real stage endpoint, same port
    assert code == 200 and h["ok"] and h["layers"] == [3, 6] and h["role"] == "last"
    assert http("GET", u + "/agent/info")[1]["state"] == "ready"
    # revoke from the Gadget -> slice unmounted, back to idle
    code, st = http("POST", u + "/local/revoke", {"lease_id": "L1"}, token=None)
    assert code == 200 and st["status"] == "revoked"
    assert http("GET", u + "/agent/info")[1]["state"] == "idle" and ag.node is None
    assert http("GET", u + "/health")[0] == 503
    # a new lease is accepted after revoke
    assert http("POST", u + "/lease/request", {"lease_id": "L2", "requested_mem_gb": 99, "model": "toy", "toy": True})[1]["status"] == "pending"
    code, st = http("POST", u + "/local/approve", {"lease_id": "L2", "granted_mem_gb": 99}, token=None)
    assert st["granted_mem_gb"] == 8.0  # clamped to --max-mem


def test_agent_reject_conflict_auth_and_ui(agents):
    ag = agents("peer", max_mem=4.0)
    u = ag.url()
    # 401 on remote endpoints without / with a wrong token
    for tok in (None, "wrong"):
        assert http("GET", u + "/agent/info", token=tok)[0] == 401
        assert http("GET", u + "/lease/status", token=tok)[0] == 401
        assert http("POST", u + "/lease/request", {"lease_id": "X"}, token=tok)[0] == 401
        assert http("POST", u + "/step", {"x": 1}, token=tok)[0] == 401
    assert ag.lease is None
    # reject path
    assert http("POST", u + "/lease/request", {"lease_id": "R1", "requested_mem_gb": 4, "model": "toy", "toy": True})[0] == 200
    code, st = http("POST", u + "/lease/request", {"lease_id": "R2", "requested_mem_gb": 4, "model": "toy", "toy": True})
    assert code == 409 and "busy" in st["detail"]  # second concurrent lease
    code, st = http("POST", u + "/local/reject", {"lease_id": "R1", "reason": "estoy usando la Mac"}, token=None)
    assert code == 200 and st["status"] == "rejected"
    code, st = http("GET", u + "/lease/status?lease_id=R1")
    assert st["status"] == "rejected" and "Mac" in st["reason"]
    assert http("GET", u + "/agent/info")[1]["state"] == "idle"
    assert http("POST", u + "/lease/commit", {"lease_id": "R1", "stage": 1, "layers": "3:6", "last": True, "toy": True})[0] == 409
    # /ui: HTML for loopback, 403 when proxied (e.g. via a tunnel) or with a foreign Host header (DNS rebinding)
    code, html = http("GET", u + "/ui", token=None)
    assert code == 200 and "<html" in html and "Aceptar" in html and "Rechazar" in html and "Soltar memoria (Revocar)" in html
    assert "https://" not in html and "<link" not in html and "@import" not in html  # self-contained: no CDN, no web fonts
    assert http("GET", u + "/ui", token=None, headers={"Cf-Connecting-Ip": "1.2.3.4"})[0] == 403
    assert http("GET", u + "/local/state", token=None, headers={"Host": "evil.example:80"})[0] == 403
    assert http("POST", u + "/local/approve", {"lease_id": "R1"}, token=None, headers={"X-Forwarded-For": "1.2.3.4"})[0] == 403
    assert http("POST", u + "/local/approve", {"lease_id": "R1"}, token=None, headers={"Origin": "https://evil.example"})[0] == 403
    assert http("POST", u + "/local/approve", None, token=None, headers={"Content-Type": "text/plain"})[0] == 415


def test_agent_auto_approve_caps_and_error_state(agents):
    ag = agents("kaggle", max_mem=24.0, backend="cuda", auto_approve=True)
    u = ag.url()
    code, st = http("POST", u + "/lease/request", {"lease_id": "A1", "requested_mem_gb": 30, "toy": True})
    assert code == 200 and st["status"] == "approved" and st["granted_mem_gb"] == 24.0
    # bad commit (not last, no next_url) is a 400 and leaves the lease approved
    assert http("POST", u + "/lease/commit", {"lease_id": "A1", "stage": 1, "layers": "2:4", "toy": True})[0] == 400
    # layers that do not end at the last layer while claiming last=true -> load error, surfaced in status
    http("POST", u + "/lease/commit", {"lease_id": "A1", "stage": 1, "layers": "2:4", "last": True, "toy": True})
    st = wait_for(lambda: (s := http("GET", u + "/lease/status")[1])["status"] == "error" and s)
    assert "must end at layer" in st["error"] and http("GET", u + "/agent/info")[1]["state"] == "error"
    assert http("POST", u + "/lease/release", {"lease_id": "A1"})[1]["status"] == "released"
    assert http("GET", u + "/agent/info")[1]["state"] == "idle"


# ----------------------------------------------------------------------------- end to end
def _approve_when_pending(ag: ResourceAgent, granted: float, seen: dict) -> threading.Thread:
    """Plays the human at the Gadget: waits for the pull request, moves the slider, clicks Aceptar."""

    def run():
        st = wait_for(lambda: (s := http("GET", ag.url() + "/local/state", token=None)[1])["lease"]["status"] == "pending" and s, timeout=60)
        seen["requested"] = st["info"]["lease"]["requested_mem_gb"]
        seen["proposed"] = st["info"]["lease"]["proposed_layers"]
        seen["approve"] = http("POST", ag.url() + "/local/approve", {"lease_id": st["lease"]["lease_id"], "granted_mem_gb": granted}, token=None)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def test_e2e_three_node_toy_pull_train_generate_release(agents, tmp_path, metrics):
    mauro = agents("mauro-mac", max_mem=8.0, backend="mlx", save_dir=str(tmp_path / "s1"))
    kaggle = agents("kaggle", max_mem=8.0, backend="cuda", auto_approve=True, save_dir=str(tmp_path / "s2"))
    seen: dict = {}
    t = _approve_when_pending(mauro, 2.5, seen)
    res = run_pull([mauro.url(), kaggle.url()], TOKEN, my_mem=8.0, my_backend="mlx", toy=True, my_name="smoke-mac", steps=12, batch=4, lr=1e-2,
                   prompt="hola", max_new_tokens=8, save_adapters=str(tmp_path / "s0"), release_after=True, approve_timeout=60, ready_timeout=60,
                   poll_interval=0.05, ui=UI(plain=True))
    t.join(10)
    assert seen["approve"][0] == 200 and seen["requested"] == 8.0
    # proposed with what peers offer (8/8/8 -> 2/2/2), final with what was granted (mauro capped at 2.5 GB -> 1 layer)
    assert [s["layers"] for s in res["proposed"]["stages"]] == [[0, 2], [2, 4], [4, 6]]
    final = [s["layers"] for s in res["plan"]["stages"]]
    assert final[0][0] == 0 and final[-1][1] == 6 and final[1][1] - final[1][0] == 1
    assert res["plan"]["stages"][1]["mem_budget_gb"] == 2.5
    tr = res["train"]
    assert len(tr["losses"]) == 12 and tr["eval_after"] < tr["eval_before"]
    assert len(res["generate"]["new_ids"]) == 8
    assert (tmp_path / "s1" / "stage1_lora.safetensors").exists() and (tmp_path / "s2" / "stage2_lora.safetensors").exists()
    assert res["released"]
    for ag in (mauro, kaggle):
        info = http("GET", ag.url() + "/agent/info")[1]
        assert info["state"] == "idle" and info["lease"]["status"] == "released" and ag.node is None
    assert mauro.steps_served >= 12
    metrics["resource_pull_toy_3node"] = {"proposed": res["proposed"]["cuts"], "final": res["plan"]["cuts"], "eval_before": tr["eval_before"], "eval_after": tr["eval_after"], "new_ids": res["generate"]["new_ids"]}


def test_e2e_pull_reject_releases_others(agents):
    ok = agents("ok-peer", max_mem=8.0, auto_approve=True)
    no = agents("no-peer", max_mem=8.0)

    def reject():
        st = wait_for(lambda: (s := http("GET", no.url() + "/local/state", token=None)[1])["lease"]["status"] == "pending" and s, timeout=60)
        http("POST", no.url() + "/local/reject", {"lease_id": st["lease"]["lease_id"], "reason": "no"}, token=None)

    th = threading.Thread(target=reject, daemon=True)
    th.start()
    with pytest.raises(PullError, match="rejected"):
        run_pull([ok.url(), no.url()], TOKEN, my_mem=8.0, toy=True, steps=1, approve_timeout=30, poll_interval=0.05, ui=UI(plain=True))
    th.join(10)
    assert http("GET", ok.url() + "/agent/info")[1]["state"] == "idle"  # its approved lease was released
    assert ok.lease["status"] == "released"


# --------------------------------------------------------------------------- consent and lease hygiene
def test_terminal_approval_never_defaults_to_yes():
    from split_lora.cli import parse_approval

    assert parse_approval("", 8.0) is None  # a stray Enter asks again, it does not give memory
    for junk in ("x", "nop", "cancelar", "-3", "0", "8 manzanas"):
        assert parse_approval(junk, 8.0) is None, junk
    assert parse_approval("n", 8.0) is False and parse_approval("NO", 8.0) is False
    assert parse_approval("s", 8.0) == 8.0 and parse_approval("Sí", 8.0) == 8.0
    assert parse_approval("4", 8.0) == 4.0 and parse_approval("2,5 GiB", 8.0) == 2.5 and parse_approval("6gb", 8.0) == 6.0


def test_commit_cannot_swap_the_approved_model_and_paths_are_refused(agents, tmp_path):
    ag = agents("consent", max_mem=8.0, auto_approve=True)
    u = ag.url()
    # a network-supplied model must not point the agent at a local directory
    for path in (str(tmp_path), "~/models", "../secret", "./x"):
        code, st = http("POST", u + "/lease/request", {"lease_id": "P" + str(len(path)), "model": path})
        assert code == 400 and "local path" in st["detail"], path
    assert http("POST", u + "/lease/request", {"lease_id": "C1", "model": "toy", "toy": True})[1]["status"] == "approved"
    code, st = http("POST", u + "/lease/commit", {"lease_id": "C1", "stage": 1, "layers": "3:6", "last": True, "toy": False, "model": "qwen3.8-27b"})
    assert code == 409 and "approved lease is for 'toy'" in st["detail"]
    assert ag.lease["status"] == "approved" and ag.node is None  # nothing was loaded


def test_remote_release_needs_the_lease_id_and_info_hides_it(agents):
    ag = agents("owner", max_mem=8.0, auto_approve=True)
    u = ag.url()
    http("POST", u + "/lease/request", {"lease_id": "secret-lease-1", "model": "toy", "toy": True})
    info = http("GET", u + "/agent/info")[1]
    assert info["lease"]["status"] == "approved" and "lease_id" not in info["lease"]
    assert http("POST", u + "/lease/release", {"lease_id": None})[0] == 400  # another token holder cannot drop it blindly
    assert http("POST", u + "/lease/release", {"lease_id": "guess"})[0] == 404
    assert ag.lease["status"] == "approved"
    assert http("GET", u + "/local/state", token=None)[1]["info"]["lease"]["lease_id"] == "secret-lease-1"  # the local Gadget still sees it
    assert http("POST", u + "/lease/release", {"lease_id": "secret-lease-1"})[1]["status"] == "released"


def test_untouched_lease_expires_and_frees_the_slice(agents):
    ag = agents("ttl", max_mem=8.0, auto_approve=True, lease_ttl_s=0.5)
    u = ag.url()
    http("POST", u + "/lease/request", {"lease_id": "T1", "model": "toy", "toy": True})
    http("POST", u + "/lease/commit", {"lease_id": "T1", "stage": 1, "layers": "3:6", "last": True, "toy": True})
    wait_for(lambda: ag.lease["status"] == "ready")
    assert ag.node is not None
    # nobody polls or trains: the reaper gives the memory back
    wait_for(lambda: ag.lease["status"] == "expired", timeout=10)
    assert ag.node is None and http("GET", u + "/agent/info")[1]["state"] == "idle"
    assert http("GET", u + "/health")[0] == 503
    # polling the lease keeps it alive
    ag.lease_ttl_s = 0.6
    http("POST", u + "/lease/request", {"lease_id": "T2", "model": "toy", "toy": True})
    t0 = time.time()
    while time.time() - t0 < 1.5:
        http("GET", u + "/lease/status?lease_id=T2")
        time.sleep(0.1)
    assert ag.lease["status"] == "approved"


def test_pull_releases_leases_by_default_and_on_ctrl_c(agents, monkeypatch):
    ok = agents("default-release", max_mem=8.0, auto_approve=True)
    res = run_pull([ok.url()], TOKEN, my_mem=8.0, toy=True, steps=1, approve_timeout=30, ready_timeout=30, poll_interval=0.05, ui=UI(plain=True))
    assert res["released"] and ok.lease["status"] == "released" and ok.node is None

    from split_lora import pull as pullmod

    def boom(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(pullmod, "_run_stage0", boom)
    with pytest.raises(KeyboardInterrupt):
        run_pull([ok.url()], TOKEN, my_mem=8.0, toy=True, steps=1, approve_timeout=30, ready_timeout=30, poll_interval=0.05,
                 release_after=False, ui=UI(plain=True))
    assert ok.lease["status"] == "released" and ok.node is None  # even with keep-leases, an aborted job gives memory back


# --------------------------------------------------------------------------- terminal panel, menu bar, pop-up
def _state(ag):
    return http("GET", ag.url() + "/local/state", token=None)[1]


def test_menubar_title_and_grant_options(agents):
    from split_lora.menubar import grant_options, title_for

    assert title_for(None) == "SL ✕"
    ag = agents("bar", max_mem=8.0)
    assert title_for(_state(ag)) == "SL ◌"
    http("POST", ag.url() + "/lease/request", {"lease_id": "M1", "model": "toy", "toy": True, "requested_mem_gb": 6})
    assert title_for(_state(ag)) == "SL ⚠ 6G"
    http("POST", ag.url() + "/local/approve", {"lease_id": "M1", "granted_mem_gb": 3}, token=None)
    assert title_for(_state(ag)) == "SL ● 3G"
    assert grant_options(12, 8) == [8.0, 4.0, 1.0] and grant_options(1.5, 8) == [1.5, 1.0] and grant_options(0.5, 8) == [1.0]


def test_popup_result_parsing_never_defaults_to_yes():
    from split_lora.popup import parse_result, script

    assert parse_result("button returned:Aceptar, text returned:6, gave up:false\n", 8.0) == 6.0
    assert parse_result("button returned:Aceptar, text returned:2,5, gave up:false\n", 8.0) == 2.5
    assert parse_result("button returned:Aceptar, text returned:mucho, gave up:false\n", 8.0) is False
    assert parse_result("button returned:Rechazar, text returned:8, gave up:false\n", 8.0) is False
    assert parse_result("button returned:, text returned:8, gave up:true\n", 8.0) is False  # nobody answered
    assert parse_result("", 8.0) is False  # closed / killed
    s = script({"requester": 'evil" & do shell script "x', "requested_mem_gb": 8, "model": "toy", "job_type": "train"}, 8.0, 60)
    assert 'default button "Rechazar"' in s and '\\"' in s  # quotes escaped: requester text cannot break out of the string


def test_share_panel_renders_every_state(agents):
    from rich.console import Console

    from split_lora.share_tui import render

    ag = agents("panel", max_mem=8.0, auto_approve=False)
    con = Console(width=100, record=True, file=open("/dev/null", "w"))

    def text(sel=None):
        con.print(render(_state(ag), sel, "http://x.local:8788"))
        return con.export_text(clear=True)

    assert "libre · esperando pedidos" in text()
    http("POST", ag.url() + "/lease/request", {"lease_id": "V1", "model": "toy", "toy": True, "requested_mem_gb": 6, "proposed_layers": [3, 6], "est_download_gb": 4.5})
    t = text(6.0)
    assert "te pide 6 GiB" in t and "capas 3–5" in t
    assert "baja ~4,5 GB" in t and "darle   6 GiB" in t
    http("POST", ag.url() + "/local/approve", {"lease_id": "V1", "granted_mem_gb": 6}, token=None)
    http("POST", ag.url() + "/lease/commit", {"lease_id": "V1", "stage": 1, "layers": "3:6", "last": True, "toy": True})
    wait_for(lambda: ag.lease["status"] == "ready")
    t = text()
    assert "prestando 6 GiB" in t and "capas 3–5 · stage 1" in t and "prestás 6 de 16 GiB" in t


# --------------------------------------------------------------------------- pull downloads its own slice while the peers fetch theirs
class _FakeClient:
    def __init__(self):
        self.polls = 0

    def get_json(self, path):
        assert path.startswith("/lease/status?lease_id=")
        self.polls += 1
        return {"status": "ready"}


def _fake_peer():
    from split_lora.pull import Peer

    return Peer("http://x", _FakeClient(), lease_id="abc123")


def test_pull_prefetches_its_slice_and_keeps_peer_leases_alive(monkeypatch):
    import time

    from split_lora import pull, stages
    from split_lora.ui import UI

    seen = []

    def slow_resolve(model, a, b, quiet=False):
        seen.append((model, a, b, quiet))
        time.sleep(0.5)
        return "/cache/slice"

    monkeypatch.setattr(stages, "resolve_model", slow_resolve)
    peer = _fake_peer()
    t, box = pull._prefetch_own_slice("mlx-community/Qwen3.8-27B-4bit", (0, 24))
    pull._await_prefetch(t, box, [peer], UI(plain=True), every=0.1)
    assert seen == [("mlx-community/Qwen3.8-27B-4bit", 0, 24, True)] and box["path"] == "/cache/slice"
    assert peer.client.polls >= 3  # the peer's lease was touched while the download ran


def test_pull_reports_a_failed_local_download(monkeypatch):
    from split_lora import pull, stages
    from split_lora.ui import UI

    def boom(model, a, b, quiet=False):
        raise OSError("disk full")

    monkeypatch.setattr(stages, "resolve_model", boom)
    t, box = pull._prefetch_own_slice("some/repo", (0, 8))
    with pytest.raises(pull.PullError, match="could not fetch your slice: disk full"):
        pull._await_prefetch(t, box, [_fake_peer()], UI(plain=True), every=0.05)


def test_stage0_source_prefers_the_local_dir_then_the_backend_checkpoint():
    from split_lora import pull

    assert pull._stage0_source("qwen3.8-27b", "/models/q-0-24", "mlx") == "/models/q-0-24"
    assert pull._stage0_source("qwen3.8-27b", None, "mlx") == "mlx-community/Qwen3.8-27B-4bit"
    assert pull._stage0_source("qwen3.8-27b", None, "cuda") == "Qwen/Qwen3.8-27B"
    assert pull._stage0_source("someone/custom", None, "mlx") == "someone/custom"


# --------------------------------------------------------------------------- small Qwen3.5 presets
def test_small_qwen35_presets_resolve_by_name_and_by_either_repo():
    for name, layers in (("qwen3.5-4b", 32), ("qwen3.5-2b", 24)):
        spec = planner.PRESETS[name]
        assert spec.n_layers == layers
        for ref in (name, spec.repos["mlx"], spec.repos["cuda"], spec.repos["cuda"].lower()):
            assert planner.preset_for(ref) is spec
        assert planner.normalize_backend("mlx") == "mlx" and spec.repo_for("mlx").startswith("mlx-community/") and spec.repo_for("cuda").startswith("Qwen/")
    assert planner.preset_for("Qwen/Qwen3.8-27B") is QWEN38_27B and planner.preset_for("mlx-community/Qwen3.8-27B-4bit") is QWEN38_27B
    assert planner.preset_for("4b") is planner.PRESETS["qwen3.5-4b"]


def test_small_model_plan_covers_its_own_layer_count_and_fits_a_mac_plus_a_gpu():
    spec = planner.resolve_model_spec("Qwen/Qwen3.5-4B")
    plan = plan_slices(spec, [NodeSpec("smoke", 11.0, "mlx"), NodeSpec("kaggle", 24.0, "cuda")], None)
    assert plan.fits and plan.n_layers == 32
    assert plan.stages[0].layers[0] == 0 and plan.stages[-1].layers[1] == 32
    assert plan.stages[0].layers[1] == plan.stages[1].layers[0]
    assert plan.stages[1].est_download_gb < 6  # a 4B model, not the 27B's tens of GB


def test_unknown_model_is_an_error_not_a_silent_27b_plan():
    with pytest.raises(PlanError, match="no memory numbers for model"):
        planner.resolve_model_spec("someone/some-llama-9b")


# --------------------------------------------------------------------------- a tunnel blip is not a dead peer
class _FlakyClient:
    """Fails the first ``fails`` status polls, then answers ``ready``."""

    def __init__(self, fails):
        self.fails, self.calls = fails, 0

    def get_json(self, path):
        self.calls += 1
        if self.calls <= self.fails:
            raise ConnectionError("HTTP 530: Cloudflare Tunnel error")
        return {"status": "ready", "granted_mem_gb": 24.0, "fetch_progress": 1.0}


def test_pull_rides_out_a_short_outage_of_a_peer():
    from split_lora import pull

    p = pull.Peer("http://x", _FlakyClient(fails=4), lease_id="abc")
    seen = []
    pull._poll([p], lambda q: q.status == "ready", 30, UI(plain=True), lambda: seen.append(p.status) or "", interval=0.01, grace=5.0)
    assert p.status == "ready" and "reconnecting" in seen and p.down_since is None


def test_pull_gives_up_on_a_peer_that_stays_unreachable():
    from split_lora import pull

    p = pull.Peer("http://x", _FlakyClient(fails=10**9), lease_id="abc")
    t0 = time.time()
    with pytest.raises(PullError, match="unreachable for"):
        pull._poll([p], lambda q: q.status == "ready", 30, UI(plain=True), lambda: "", interval=0.01, grace=0.3)
    assert 0.3 <= time.time() - t0 < 5


def test_memory_line_never_raises():
    from split_lora.agent import memory_line

    line = memory_line()
    assert line is None or "GiB" in line


# --------------------------------------------------------------------------- nodes: who is in the pool
def test_nodes_lists_the_pool_remembers_it_and_flags_a_dead_peer(tmp_path, monkeypatch, capsys):
    from split_lora import cli, config

    monkeypatch.setenv("SPLIT_LORA_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("SPLIT_LORA_TOKEN", TOKEN)
    a = ResourceAgent("mauro-mac", 8.0, "mlx", TOKEN, "127.0.0.1", 0, hw_mem_gb=16.0, notify_fn=lambda *x: None).start()
    b = ResourceAgent("kaggle-smoke", 24.0, "cuda", TOKEN, "127.0.0.1", 0, hw_mem_gb=31.3, notify_fn=lambda *x: None).start()
    try:
        cli.main(["nodes", a.url(), b.url(), "--json"])
        nodes = json.loads(capsys.readouterr().out)["nodes"]
        assert [n["name"] for n in nodes[1:]] == ["mauro-mac", "kaggle-smoke"] and nodes[0]["url"] is None
        assert [n["state"] for n in nodes[1:]] == ["idle", "idle"] and all(n["ok"] for n in nodes)
        assert config.load()["peers"] == [a.url(), b.url()]  # remembered, in chain order
        cli.main(["nodes", "--plain"])  # no arguments: the saved list
        out = capsys.readouterr().out
        assert "3 de 3 conectados" in out and "mauro-mac" in out and "kaggle-smoke" in out
    finally:
        b.stop()
    try:
        with pytest.raises(SystemExit):
            cli.main(["nodes", "--json"])
        nodes = json.loads(capsys.readouterr().out)["nodes"]
        assert [n["ok"] for n in nodes] == [True, True, False]
        cli.main(["nodes", "--forget"])
        assert "peers" not in config.load()
    finally:
        a.stop()


# --------------------------------------------------------------------------- a "cuda" node without a GPU must say so
def test_share_refuses_backend_cuda_without_a_gpu(monkeypatch):
    from split_lora import cli

    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="no NVIDIA GPU"):
        cli.main(["share", "--backend", "cuda", "--token", TOKEN, "--port", "0"])


def test_cuda_agent_will_not_load_a_real_slice_on_cpu(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ag = ResourceAgent("kaggle", 24.0, "cuda", TOKEN, "127.0.0.1", 0, hw_mem_gb=31.3, notify_fn=lambda *x: None)
    try:
        assert ag._segment_backend(toy_mode=True) == "torch"  # the toy may run anywhere
        with pytest.raises(RuntimeError, match="sees no GPU"):
            ag._segment_backend(toy_mode=False)
    finally:
        ag.httpd.server_close()


# --------------------------------------------------------------------------- ayni run: everything filled in
def test_run_reuses_a_slice_already_downloaded_when_the_cut_still_fits():
    from split_lora import cli

    spec = planner.PRESETS["qwen3.5-4b"]
    nodes = [NodeSpec("smoke", 11.0, "mlx"), NodeSpec("k1", 24.0, "cuda"), NodeSpec("k2", 24.0, "cuda")]
    base = plan_slices(spec, nodes).cuts
    cuts = cli._cuts_reusing_cache(spec, nodes, [11])
    assert cuts[0] == 11 and len(cuts) == len(base) and cuts == sorted(set(cuts)) and cuts[-1] < 32
    assert plan_slices(spec, nodes, cuts).fits
    assert cli._cuts_reusing_cache(spec, nodes, []) is None  # nothing cached: the planner decides
    tiny = [NodeSpec("smoke", 2.0, "mlx"), NodeSpec("k1", 24.0, "cuda")]
    assert cli._cuts_reusing_cache(planner.PRESETS["qwen3.8-27b"], tiny, [60]) is None  # a cached slice too big for this machine


def test_run_builds_the_pull_for_the_saved_pool(tmp_path, monkeypatch, capsys):
    from split_lora import cli, config

    monkeypatch.setenv("SPLIT_LORA_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("SPLIT_LORA_TOKEN", TOKEN)
    with pytest.raises(SystemExit, match="nobody to ask"):
        cli.main(["run"])
    ag = ResourceAgent("kaggle", 24.0, "cuda", TOKEN, "127.0.0.1", 0, hw_mem_gb=30.0, auto_approve=True, notify_fn=lambda *x: None).start()
    try:
        config.save({"peers": [ag.url()]})
        cli.main(["run"])  # toy by default
        out = capsys.readouterr().out
        assert f"ayni pull {ag.url()} --toy --steps 10" in out and "--prompt" not in out and "Held-out loss" in out
        with pytest.raises(SystemExit, match="unknown model"):
            cli.main(["run", "gpt-9"])
    finally:
        ag.stop()


def test_help_is_a_guide_with_the_short_commands():
    from split_lora import cli

    text = cli.build_parser().format_help()
    for line in ("ayni setup", "ayni share", "ayni nodes", "ayni run 4b", "ayni rehearse"):
        assert line in text


# --------------------------------------------------------------------------- the bank task and the before/after examples
def test_run_uses_the_bank_task_and_asks_for_one_unseen_example(tmp_path, monkeypatch, capsys):
    from split_lora import cli, config

    monkeypatch.setenv("SPLIT_LORA_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("SPLIT_LORA_TOKEN", TOKEN)
    config.save({"peers": ["http://127.0.0.1:9"], "mem": 11})  # nobody there: the cut is left to pull
    seen = []
    monkeypatch.setattr(cli, "cmd_pull", seen.append)
    cli.main(["run", "4b"])
    a = seen[0]
    assert a.model == "qwen3.5-4b" and a.my_mem == "11" and a.train_data.endswith("examples/bank_task_train.jsonl")
    assert a.eval_data.endswith("bank_task_val.jsonl") and a.demo_data.endswith("bank_task_test.jsonl") and a.demo == 1
    rows = cli._demo_rows(a.demo_data, a.demo)
    assert len(rows) == 1 and rows[0]["prompt"].endswith("JSON:") and json.loads(rows[0]["expected"])["moneda"] in ("ARS", "USD")
    cli.main(["run", "4b", "--show", "0", "--task", "json"])
    assert seen[1].demo_data is None and seen[1].train_data.endswith("json_task_train.jsonl")


def test_same_answer_compares_json_not_spacing():
    from split_lora.pull import same_answer

    gold = '{"comercio": "Rappi", "monto_centavos": 2352800, "flags": []}'
    assert same_answer('{"monto_centavos":2352800,"comercio":"Rappi","flags":[]}', gold)
    assert not same_answer('{"comercio": "Rappi", "monto_centavos": 23528, "flags": []}', gold)
    assert not same_answer("no es json", gold) and not same_answer("", gold) and not same_answer("x", None)
    assert same_answer(" 32 50 ", "32 50")


def test_bank_task_files_are_what_the_trainer_reads():
    from pathlib import Path

    from split_lora.data import read_jsonl

    ex = Path(__file__).resolve().parent.parent / "examples"
    sizes = {n: len(read_jsonl(ex / f"bank_task_{n}.jsonl")) for n in ("train", "val", "test")}
    assert sizes == {"train": 120, "val": 20, "test": 40}
    row = read_jsonl(ex / "bank_task_test.jsonl")[0]
    assert row["completion"].endswith("\n") and json.loads(row["completion"]) == row["gold"]
