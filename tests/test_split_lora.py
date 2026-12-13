"""Executable definition of the split-lora package. CPU only.

Every chain test runs real HTTP servers on 127.0.0.1 ephemeral ports and
compares against a single segment that owns all layers (the unsplit model).
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from split_lora import adapters, fetch, protocol, safetensors_io, toy
from split_lora.node import ChainHead, StageNode, generate_local
from split_lora.stages import build_segment
from split_lora.transport import AuthError, Client, RemoteError, StageHTTPServer

try:
    import mlx.core  # noqa: F401

    HAS_MLX = True
except Exception:
    HAS_MLX = False
try:
    import mlx_lm  # noqa: F401

    HAS_MLX_LM = True
except Exception:
    HAS_MLX_LM = False
try:
    from transformers import Qwen3_5TextConfig  # noqa: F401

    HAS_QWEN35 = True
except Exception:
    HAS_QWEN35 = False

needs_mlx = pytest.mark.skipif(not HAS_MLX, reason='mlx not installed (pip install "mlx[cpu]" on Linux, mlx on Apple Silicon)')
needs_mlx_lm = pytest.mark.skipif(not (HAS_MLX and HAS_MLX_LM), reason="mlx / mlx-lm not installed")
needs_qwen35 = pytest.mark.skipif(not HAS_QWEN35, reason="this transformers has no Qwen3.5 architecture")

TOKEN = "test-token-123"
CFG = toy.ToyConfig(n_layers=6)
B_STD = 0.02  # nonzero B so dL/dA is not trivially zero


# ----------------------------------------------------------------------------- helpers
class Chain:
    """Stage 0 in-process + stages 1..N-1 behind real HTTP servers."""

    def __init__(self, cuts, backends, make, wire="fp32", save_dirs=None):
        self.segs = [make(be, a, b) for be, (a, b) in zip(backends, cuts)]
        self.servers = []
        nxt = None
        for i in range(len(self.segs) - 1, 0, -1):
            node = StageNode(self.segs[i], i, next_url=nxt, token=TOKEN, wire=wire, save_dir=(save_dirs or {}).get(i))
            srv = StageHTTPServer(node, TOKEN, "127.0.0.1", 0).start()
            self.servers.insert(0, srv)
            nxt = srv.url()
        self.head = ChainHead(self.segs[0], nxt, TOKEN, wire=wire)

    def grads(self):
        g = {}
        for s in self.segs:
            g.update(s.lora_grads())
        return g

    def state(self):
        st = {}
        for s in self.segs:
            st.update(s.lora_state())
        return st

    def close(self):
        for s in self.servers:
            s.stop()


def toy_make(be, a, b, lr=1e-2):
    return build_segment(be, (a, b), toy_cfg=CFG, lora_b_std=B_STD, lr=lr)


def max_diff(x: dict, y: dict) -> float:
    assert set(x) == set(y), (sorted(set(x) ^ set(y)))[:5]
    return max(float(np.abs(np.asarray(x[k], np.float64) - np.asarray(y[k], np.float64)).max()) for k in x)


def batch(i, bsz=2, seq=16):
    return toy.make_batch(CFG, bsz, seq, i)


def run_parity(cuts, backends, metrics, key, tol=1e-4):
    ref = toy_make("torch", 0, CFG.n_layers)
    ch = Chain(cuts, backends, toy_make)
    try:
        ids, lab = batch(0)
        st = ch.head.train_micro(ids, lab, step=False)
        ref_loss, _ = ref.loss_backward(ids, lab)
        g, rg = ch.grads(), ref.lora_grads()
        d = max_diff(g, rg)
        gmax = max(float(np.abs(v).max()) for v in rg.values())
        a_min = min(float(np.abs(v).max()) for k, v in rg.items() if k.endswith("lora_A"))
        metrics[key] = {
            "cuts": [list(c) for c in cuts],
            "backends": backends,
            "loss_split": st["loss"],
            "loss_unsplit": ref_loss,
            "loss_abs_diff": abs(st["loss"] - ref_loss),
            "max_abs_grad_diff": d,
            "max_abs_grad": gmax,
            "lora_tensors_compared": len(rg),
            "bytes_up_stage0": st["bytes_up"],
        }
        print(f"\n[{key}] max |grad diff| = {d:.3e} over {len(rg)} LoRA tensors; loss diff {abs(st['loss'] - ref_loss):.3e}")
        assert a_min > 0, "a dL/dA is all zeros; the test would be trivial"
        assert abs(st["loss"] - ref_loss) < tol
        assert d < tol
        return d
    finally:
        ch.close()


# ----------------------------------------------------------------------------- protocol
@pytest.mark.parametrize("wire", ["fp32", "fp16"])
def test_sbc1_roundtrip(wire):
    rng = np.random.default_rng(0)
    h = rng.standard_normal((2, 5, 7)).astype(np.float32)
    lab = rng.integers(-100, 50, (2, 5))
    frame = protocol.encode({"h": h, "labels": lab}, {"step": True, "lr": 1e-3}, wire=wire)
    out, meta = protocol.decode(frame)
    assert frame[:4] == b"SBC1"
    assert meta == {"step": True, "lr": 1e-3}
    assert out["labels"].dtype == np.int64 and np.array_equal(out["labels"], lab)
    if wire == "fp32":
        assert out["h"].dtype == np.float32 and np.array_equal(out["h"], h)
    else:
        assert out["h"].dtype == np.float16 and np.array_equal(out["h"], h.astype(np.float16))
    assert len(frame) - protocol.payload_bytes(h.shape, wire) - lab.size * 8 < 400
    with pytest.raises(protocol.ProtocolError):
        protocol.decode(b"XXXX" + frame[4:])


def test_sbc1_compatible_with_spike():
    """Byte-identical to the spike's protocol, which the Kaggle kernels use."""
    spike = Path(__file__).resolve().parents[1] / "spikes" / "option-c-split-lora"
    sys.path.insert(0, str(spike))
    try:
        import importlib

        sp = importlib.import_module("protocol")
        h = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        lab = np.arange(6).reshape(2, 3)
        for wire in ("fp32", "fp16"):
            assert sp.encode({"h": h, "labels": lab}, {"a": 1}, wire) == protocol.encode({"h": h, "labels": lab}, {"a": 1}, wire)
    finally:
        sys.path.remove(str(spike))
        sys.modules.pop("protocol", None)


# ----------------------------------------------------------------------------- parity: toy torch
def test_parity_3stage_http(metrics):
    d = run_parity([(0, 2), (2, 4), (4, 6)], ["torch"] * 3, metrics, "parity_3stage_torch_fp32")
    metrics["max_abs_grad_diff_3stage"] = d


def test_parity_2stage_http(metrics):
    run_parity([(0, 3), (3, 6)], ["torch"] * 2, metrics, "parity_2stage_torch_fp32")


def test_parity_3stage_grad_accum(metrics):
    accum = 3
    ref = toy_make("torch", 0, 6)
    ch = Chain([(0, 2), (2, 4), (4, 6)], ["torch"] * 3, toy_make)
    try:
        losses, rlosses = [], []
        for m in range(accum):
            ids, lab = batch(m)
            st = ch.head.train_micro(ids, lab, step=False, loss_scale=1 / accum)
            rl, _ = ref.loss_backward(ids, lab, 1 / accum)
            losses.append(st["loss"])
            rlosses.append(rl)
        d_grad = max_diff(ch.grads(), ref.lora_grads())
        # now the stepping micro-batch: every stage applies AdamW once
        ids, lab = batch(accum)
        ch.head.train_micro(ids, lab, step=True, loss_scale=1 / accum)
        ref.loss_backward(ids, lab, 1 / accum)
        ref.step()
        d_w = max_diff(ch.state(), ref.lora_state())
        h = ch.head.health()
        assert h["opt_steps"] == 1 and h["next"]["opt_steps"] == 1
        metrics["parity_3stage_grad_accum"] = {"micro_batches": accum + 1, "max_abs_grad_diff": d_grad, "max_abs_weight_diff_after_step": d_w, "loss_max_diff": max(abs(a - b) for a, b in zip(losses, rlosses))}
        print(f"\n[grad_accum] grads {d_grad:.3e}, weights after step {d_w:.3e}")
        assert d_grad < 1e-4 and d_w < 1e-6
    finally:
        ch.close()


def test_parity_3stage_multi_step(metrics):
    steps = 6
    ref = toy_make("torch", 0, 6)
    ch = Chain([(0, 2), (2, 4), (4, 6)], ["torch"] * 3, toy_make)
    try:
        ls, rs = [], []
        for s in range(steps):
            lr = 1e-2 * (0.5 if s >= 3 else 1.0)  # stage 0 drives the lr for the whole chain
            ids, lab = batch(s)
            ls.append(ch.head.train_micro(ids, lab, step=True, lr=lr)["loss"])
            rl, _ = ref.loss_backward(ids, lab)
            ref.step(lr)
            rs.append(rl)
        d_w = max_diff(ch.state(), ref.lora_state())
        d_l = max(abs(a - b) for a, b in zip(ls, rs))
        metrics["parity_3stage_adamw_steps"] = {"steps": steps, "loss_split": ls, "loss_unsplit": rs, "max_loss_diff": d_l, "max_abs_weight_diff": d_w}
        print(f"\n[multi-step] {steps} AdamW steps: loss diff {d_l:.3e}, weight diff {d_w:.3e}; loss {ls[0]:.4f} -> {ls[-1]:.4f}")
        assert d_l < 1e-5 and d_w < 1e-5
        assert ls[-1] < ls[0]
    finally:
        ch.close()


def test_parity_fp16_wire(metrics):
    ref = toy_make("torch", 0, 6)
    ch = Chain([(0, 2), (2, 4), (4, 6)], ["torch"] * 3, toy_make, wire="fp16")
    try:
        ids, lab = batch(0)
        st = ch.head.train_micro(ids, lab, step=False)
        rl, _ = ref.loss_backward(ids, lab)
        rg = ref.lora_grads()
        d = max_diff(ch.grads(), rg)
        rel = d / max(float(np.abs(v).max()) for v in rg.values())
        metrics["parity_3stage_fp16_wire"] = {"max_abs_grad_diff": d, "rel_to_max_grad": rel, "loss_abs_diff": abs(st["loss"] - rl)}
        assert rel < 1e-2
    finally:
        ch.close()


# ----------------------------------------------------------------------------- MLX
@needs_mlx
def test_parity_mlx_middle_relay(metrics):
    """The venue topology on the toy: torch stage 0 -> MLX middle (mx.vjp + mx.checkpoint) -> torch last."""
    run_parity([(0, 2), (2, 4), (4, 6)], ["torch", "mlx", "torch"], metrics, "parity_3stage_torch_mlx_torch")


@needs_mlx
def test_parity_mlx_all_stages(metrics):
    run_parity([(0, 2), (2, 4), (4, 6)], ["mlx", "mlx", "torch"], metrics, "parity_3stage_mlx_mlx_torch")
    run_parity([(0, 2), (2, 4), (4, 6)], ["mlx", "mlx", "mlx"], metrics, "parity_3stage_mlx_mlx_mlx")


@needs_mlx
def test_mlx_multi_step_and_accum(metrics):
    ref = toy_make("torch", 0, 6)
    ch = Chain([(0, 2), (2, 4), (4, 6)], ["mlx", "mlx", "torch"], toy_make)
    try:
        for s in range(3):
            for m in range(2):
                ids, lab = batch(2 * s + m)
                ch.head.train_micro(ids, lab, step=(m == 1), loss_scale=0.5)
                ref.loss_backward(ids, lab, 0.5)
            ref.step()
        d = max_diff(ch.state(), ref.lora_state())
        metrics["parity_mlx_3steps_accum2"] = {"max_abs_weight_diff": d}
        assert d < 1e-4
    finally:
        ch.close()


# ----------------------------------------------------------------------------- generate
@pytest.mark.parametrize("backends", [["torch"] * 3, pytest.param(["mlx", "mlx", "torch"], marks=needs_mlx)])
def test_split_generate_equals_unsplit(backends, metrics):
    ref = toy_make("torch", 0, 6)
    ch = Chain([(0, 2), (2, 4), (4, 6)], backends, toy_make)
    try:
        for s in range(3):  # train a little so the adapters matter
            ids, lab = batch(s)
            ch.head.train_micro(ids, lab)
            ref.loss_backward(ids, lab)
            ref.step()
        prompt = [5, 7, 9, 11]
        want = generate_local(ref, prompt, 20)
        assert generate_local(ref, prompt, 20, use_cache=True) == want
        got_cache = ch.head.generate(prompt, 20, use_cache=True)
        got_full = ch.head.generate(prompt, 20, use_cache=False)
        metrics[f"generate_{'_'.join(backends)}"] = {"prompt": prompt, "unsplit": want, "split_kv_cache": got_cache, "split_no_cache": got_full}
        assert got_cache == want and got_full == want
    finally:
        ch.close()


# ----------------------------------------------------------------------------- adapters
def test_adapters_save_reload(tmp_path, metrics):
    dirs = {1: str(tmp_path / "mauro"), 2: str(tmp_path / "kaggle")}
    ch = Chain([(0, 2), (2, 4), (4, 6)], ["torch"] * 3, toy_make, save_dirs=dirs)
    try:
        for s in range(4):
            ch.head.train_micro(*batch(s))
        held = batch(999)
        loss_trained = ch.head.eval_loss(*held)
        gen_trained = ch.head.generate([3, 4, 5], 12)
        saved = ch.head.save(str(tmp_path / "smoke"))
        assert [s["stage"] for s in saved["stages"]] == [0, 1, 2]
        m1 = adapters.read_manifest(dirs[1], 1)
        assert m1["layers"] == [2, 4] and m1["rank"] == 4 and m1["n_layers"] == 6
        state_trained = ch.state()
    finally:
        ch.close()
    fresh = Chain([(0, 2), (2, 4), (4, 6)], ["torch"] * 3, toy_make, save_dirs=dirs)
    try:
        assert abs(fresh.head.eval_loss(*held) - loss_trained) > 1e-4  # fresh init differs
        fresh.head.load(str(tmp_path / "smoke"), remote=True)
        loss_reloaded = fresh.head.eval_loss(*held)
        assert max_diff(fresh.state(), state_trained) == 0.0
        assert loss_reloaded == loss_trained
        assert fresh.head.generate([3, 4, 5], 12) == gen_trained
        metrics["adapters_save_reload"] = {"loss_trained": loss_trained, "loss_reloaded": loss_reloaded, "abs_diff": abs(loss_reloaded - loss_trained), "generations_identical": True}
    finally:
        fresh.close()
    wrong = toy_make("torch", 0, 3)
    with pytest.raises(ValueError, match="layers"):
        adapters.load_stage(wrong, tmp_path / "smoke", 0)


@needs_mlx
def test_adapters_cross_backend(tmp_path):
    """Adapters saved by an MLX stage load into the torch stage of the same slice, and vice versa."""
    m = toy_make("mlx", 2, 4)
    t = toy_make("torch", 2, 4)
    m.load_lora_state({k: v + 0.01 for k, v in m.lora_state().items()})
    adapters.save_stage(m, tmp_path, 1)
    adapters.load_stage(t, tmp_path, 1)
    assert max_diff(t.lora_state(), m.lora_state()) == 0.0


# ----------------------------------------------------------------------------- auth / misconfig
def test_wrong_token_is_401():
    seg = toy_make("torch", 3, 6)
    srv = StageHTTPServer(StageNode(seg, 1, token=TOKEN), TOKEN).start()
    try:
        for tok in ("wrong", ""):
            req = urllib.request.Request(srv.url() + "/health", headers={"Authorization": f"Bearer {tok}"})
            with pytest.raises(urllib.error.HTTPError) as ei:
                urllib.request.urlopen(req, timeout=5)
            assert ei.value.code == 401
        req = urllib.request.Request(srv.url() + "/step", data=b"x" * 10, method="POST")
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req, timeout=5)
        assert ei.value.code == 401
        with pytest.raises(AuthError):
            Client(srv.url(), "nope", retries=0).health()
        assert Client(srv.url(), TOKEN).health()["ok"] is True
        assert seg.lora_grads() == {}  # nothing ran
    finally:
        srv.stop()


def test_layer_boundary_mismatch_is_409():
    last = toy_make("torch", 4, 6)
    srv = StageHTTPServer(StageNode(last, 1, token=TOKEN), TOKEN).start()
    try:
        head = ChainHead(toy_make("torch", 0, 3), srv.url(), TOKEN, retries=0)
        with pytest.raises(RemoteError) as ei:
            head.train_micro(*batch(0))
        assert ei.value.status == 409 and b"layer" in ei.value.body
    finally:
        srv.stop()


def test_retry_is_idempotent():
    """A replayed req_id returns the cached answer instead of stepping twice."""
    seg = toy_make("torch", 3, 6)
    node = StageNode(seg, 1, token=TOKEN)
    h = toy_make("torch", 0, 3).forward_train(batch(0)[0])[0]
    frame = protocol.encode({"h": h, "labels": batch(0)[1]}, {"step": True, "req_id": "abc", "at_layer": 3}, "fp32")
    r1 = node.handle_step(frame)
    r2 = node.handle_step(frame)
    assert r1 == r2 and node.opt_steps == 1


# ----------------------------------------------------------------------------- fetch
class RangeServer:
    """Serves a directory as <endpoint>/<repo>/resolve/<rev>/<file> with Range support; logs every request."""

    def __init__(self, root: Path):
        self.root = root
        self.log: list[tuple[str, int | None, int | None]] = []
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                parts = self.path.split("/resolve/", 1)
                fn = parts[1].split("/", 1)[1] if len(parts) == 2 else ""
                p = srv.root / fn
                if not fn or not p.is_file():
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                data = p.read_bytes()
                rng = self.headers.get("Range")
                if rng:
                    a, b = rng.split("=")[1].split("-")
                    a, b = int(a), int(b) + 1
                    srv.log.append((fn, a, b))
                    body = data[a:b]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {a}-{b - 1}/{len(data)}")
                else:
                    srv.log.append((fn, None, None))
                    body = data
                    self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.endpoint = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def stop(self):
        self.httpd.shutdown()


def make_fake_repo(root: Path, n_layers=6, shards=3) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    tensors = {"model.embed_tokens.weight": rng.standard_normal((50, 8)).astype(np.float32), "model.norm.weight": np.ones(8, np.float32), "lm_head.weight": rng.standard_normal((50, 8)).astype(np.float16), "model.visual.patch.weight": np.zeros((4, 4), np.float32)}
    for i in range(n_layers):
        for n in ("self_attn.q_proj.weight", "mlp.down_proj.weight", "input_layernorm.weight"):
            tensors[f"model.layers.{i}.{n}"] = rng.standard_normal((8, 8) if "proj" in n else (8,)).astype(np.float32)
    keys = sorted(tensors)
    wm, total = {}, 0
    for s in range(shards):
        part = {k: tensors[k] for k in keys[s::shards]}
        fn = f"model-{s + 1:05d}-of-{shards:05d}.safetensors"
        safetensors_io.save(part, root / fn, metadata={"format": "pt"})
        wm.update({k: fn for k in part})
        total += sum(v.nbytes for v in part.values())
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": wm}))
    (root / "config.json").write_text(json.dumps({"num_hidden_layers": n_layers, "hidden_size": 8, "vocab_size": 50, "tie_word_embeddings": False}))
    (root / "tokenizer.json").write_text("{}")
    return tensors


@pytest.mark.parametrize("layers", [(0, 2), (2, 4), (4, 6)])
def test_fetch_range_only_needed_bytes(tmp_path, layers, metrics):
    repo = tmp_path / "repo"
    repo.mkdir()
    tensors = make_fake_repo(repo)
    srv = RangeServer(repo)
    try:
        src = fetch.Source("org/fake", endpoint=srv.endpoint, token="hf_x", retries=0)
        a, b = layers
        plan = fetch.plan(src, a, b)
        srv.log.clear()
        out = tmp_path / "out"
        info = fetch.fetch(src, a, b, out, progress=False)
        expect = {k for k in tensors if (k.startswith("model.layers.") and a <= int(k.split(".")[2]) < b)}
        if a == 0:
            expect.add("model.embed_tokens.weight")
        if b == 6:
            expect |= {"model.norm.weight", "lm_head.weight"}
        got = {}
        for f in out.glob("model-*.safetensors"):
            t, _ = safetensors_io.load(f)
            got.update(t)
        assert set(got) == expect
        for k in expect:
            assert got[k].dtype == tensors[k].dtype and np.array_equal(got[k], tensors[k])
        idx = json.loads((out / "model.safetensors.index.json").read_text())
        assert set(idx["weight_map"]) == expect
        assert (out / "config.json").exists() and (out / "tokenizer.json").exists()
        # every ranged byte read is either a header or a needed tensor span
        ranged = [(f, s, e) for f, s, e in srv.log if s is not None]
        whole = {f for f, s, _ in srv.log if s is None}
        assert not any(f.endswith(".safetensors") for f in whole), "a shard was downloaded whole"
        needed = sum(nb for nb in (tensors[k].nbytes for k in expect))
        span_bytes = sum(e - s for f, s, e in ranged if s >= 8 + next(sp.header_len for sp in plan.shards if sp.name == f))
        assert span_bytes == needed == info["bytes_needed"]
        allowed = {(sp.name, s, e) for sp in plan.shards for s, e in sp.spans}
        for f, s, e in ranged:
            sp = next(x for x in plan.shards if x.name == f)
            assert (s, e) in {(0, 8), (8, 8 + sp.header_len)} or (f, s, e) in allowed
        total_tensor = sum(v.nbytes for v in tensors.values())
        metrics[f"fetch_layers_{a}_{b}"] = {"bytes_needed": needed, "bytes_total": total_tensor, "range_requests": len(ranged)}
        # second run is a no-op
        assert fetch.fetch(src, a, b, out, progress=False)["bytes_downloaded_now"] == 0
    finally:
        srv.stop()


# ----------------------------------------------------------------------------- real architecture (tiny Qwen3.5)
@pytest.fixture(scope="module")
def qwen35_repo(tmp_path_factory):
    from fake_hf import make_fake_qwen35_repo

    return make_fake_qwen35_repo(tmp_path_factory.mktemp("qwen35"))


def _hf_make(model_dir):
    def make(be, a, b):
        return build_segment(be, (a, b), model=str(model_dir), lora_b_std=B_STD, lora_r=4, lora_alpha=8)

    return make


def _qwen_batch():
    ids = np.random.default_rng(0).integers(3, 96, (1, 12))
    lab = np.roll(ids, -1, 1)
    lab[:, -1] = -100
    lab[:, :4] = -100  # prompt positions are masked
    return ids, lab


@needs_qwen35
def test_hf_segment_matches_transformers(qwen35_repo, metrics):
    """A segment owning all 8 layers (LoRA B=0) gives the same loss as transformers' own model."""
    import torch
    from fake_hf import tiny_qwen35_config
    from safetensors.torch import load_file
    from transformers import Qwen3_5ForCausalLM

    seg = build_segment("torch", (0, 8), model=str(qwen35_repo), lora_r=4, lora_alpha=8)
    ids, lab = _qwen_batch()
    sd = {}
    for f in qwen35_repo.glob("model-*.safetensors"):
        sd.update(load_file(str(f)))
    m = Qwen3_5ForCausalLM(tiny_qwen35_config()).float()
    m.load_state_dict({k.replace("model.language_model.", "model."): v for k, v in sd.items() if "visual" not in k and "mtp" not in k})
    with torch.no_grad():
        logits = m(torch.tensor(ids)).logits[0]
    lt = torch.tensor(lab[0])
    ref = torch.nn.functional.cross_entropy(logits[lt != -100], lt[lt != -100]).item()
    got = seg.eval_loss(ids, lab)
    metrics["qwen35_tiny_segment_vs_transformers"] = {"segment_loss": got, "transformers_loss": ref, "abs_diff": abs(got - ref)}
    assert abs(got - ref) < 1e-5


@needs_qwen35
@pytest.mark.parametrize("backends", [["torch"] * 3, pytest.param(["mlx", "mlx", "torch"], marks=needs_mlx_lm)])
def test_hf_qwen35_3stage_parity_and_generate(qwen35_repo, backends, metrics):
    """Hybrid linear/full-attention model split 0:3 | 3:5 | 5:8; layers 0-2 are linear-attention only."""
    make = _hf_make(qwen35_repo)
    ref = make("torch", 0, 8)
    ch = Chain([(0, 3), (3, 5), (5, 8)], backends, make)
    try:
        ids, lab = _qwen_batch()
        st = ch.head.train_micro(ids, lab, step=False)
        rl, _ = ref.loss_backward(ids, lab)
        d = max_diff(ch.grads(), ref.lora_grads())
        ch.head.seg.zero_grad()
        ref.zero_grad()
        prompt = [int(x) for x in ids[0]]
        want = generate_local(ref, prompt, 6)
        got = ch.head.generate(prompt, 6, use_cache=True)
        metrics[f"qwen35_tiny_3stage_{'_'.join(backends)}"] = {"loss_split": st["loss"], "loss_unsplit": rl, "max_abs_grad_diff": d, "lora_tensors": len(ref.lora_grads() or ch.grads()), "generate_split": got, "generate_unsplit": want}
        assert abs(st["loss"] - rl) < 1e-5 and d < 1e-4
        assert got == want
    finally:
        ch.close()


@needs_qwen35
@needs_mlx_lm
def test_mlx_4bit_quantized_split(qwen35_repo, tmp_path, metrics):
    """mlx_lm 4-bit conversion (QuantizedLinear + LoRA), fetched by Range, split 3-way vs the unsplit 4-bit model."""
    from mlx_lm import convert

    q = tmp_path / "q4"
    convert(str(qwen35_repo), str(q), quantize=True, q_group_size=32, q_bits=4)
    srv = RangeServer(q)
    try:
        src = fetch.Source("mlx/fake-4bit", endpoint=srv.endpoint, retries=0)
        dirs = {}
        for a, b in [(0, 3), (3, 5), (5, 8)]:
            dirs[(a, b)] = tmp_path / f"slice_{a}_{b}"
            fetch.fetch(src, a, b, dirs[(a, b)], progress=False)
    finally:
        srv.stop()

    def make(be, a, b):
        return build_segment(be, (a, b), model=str(dirs[(a, b)] if (a, b) in dirs else q), lora_b_std=B_STD, lora_r=4, lora_alpha=8)

    ref = make("mlx", 0, 8)
    assert type(ref.lora["layers.0.linear_attn.in_proj_qkv"].base).__name__ == "QuantizedLinear"
    ch = Chain([(0, 3), (3, 5), (5, 8)], ["mlx"] * 3, make)
    try:
        ids, lab = _qwen_batch()
        st = ch.head.train_micro(ids, lab, step=False)
        rl, _ = ref.loss_backward(ids, lab)
        d = max_diff(ch.grads(), ref.lora_grads())
        prompt = [int(x) for x in ids[0]]
        ref.zero_grad()
        want = generate_local(ref, prompt, 6)
        got = ch.head.generate(prompt, 6)
        metrics["mlx_4bit_tiny_3stage_fetched_slices"] = {"loss_split": st["loss"], "loss_unsplit": rl, "max_abs_grad_diff": d, "generate_identical": got == want}
        assert abs(st["loss"] - rl) < 1e-5 and d < 1e-4 and got == want
    finally:
        ch.close()


# ----------------------------------------------------------------------------- CLI end to end
def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _wait_health(url: str, timeout: float = 60) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            return Client(url, TOKEN, timeout=5, retries=0).health()
        except Exception:
            time.sleep(0.3)
    raise TimeoutError(url)


def test_cli_three_processes(tmp_path, metrics):
    """split-lora serve x2 + split-lora train, as separate OS processes (toy model)."""
    exe = [sys.executable, "-m", "split_lora.cli"]
    p2, p1 = _free_port(), _free_port()
    common = ["--toy", "--token", TOKEN, "--host", "127.0.0.1"]
    procs = []
    try:
        procs.append(subprocess.Popen(exe + ["serve", "--stage", "2", "--layers", "4:6", "--last", "--port", str(p2), "--save-dir", str(tmp_path / "s2"), *common], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
        _wait_health(f"http://127.0.0.1:{p2}")
        procs.append(subprocess.Popen(exe + ["serve", "--stage", "1", "--layers", "2:4", "--next-url", f"http://127.0.0.1:{p2}", "--port", str(p1), "--save-dir", str(tmp_path / "s1"), *common], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
        h = _wait_health(f"http://127.0.0.1:{p1}")
        assert h["next"]["layers"] == [4, 6]
        r = subprocess.run(exe + ["train", "--stage", "0", "--layers", "0:2", "--next-url", f"http://127.0.0.1:{p1}", "--toy", "--token", TOKEN, "--steps", "8", "--grad-accum", "2", "--save-adapters", str(tmp_path / "s0")], capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr[-2000:]
        lines = [json.loads(x) for x in r.stdout.splitlines() if x.startswith("{")]
        losses = [x["loss"] for x in lines if "micro" in x]
        assert len(losses) == 16 and losses[-1] < losses[0]
        assert (tmp_path / "s1" / "stage1_lora.safetensors").exists() and (tmp_path / "s2" / "stage2_manifest.json").exists()
        assert (tmp_path / "s0" / "stage0_lora.safetensors").exists()
        g = subprocess.run(exe + ["generate", "--layers", "0:2", "--next-url", f"http://127.0.0.1:{p1}", "--toy", "--token", TOKEN, "--prompt", "1 2 3", "--max-new-tokens", "5", "--load-adapters", str(tmp_path / "s0")], capture_output=True, text=True, timeout=120)
        assert g.returncode == 0, g.stderr[-2000:]
        assert len(json.loads(g.stdout.strip().splitlines()[-1])["new_ids"]) == 5
        hops = [x["hops_ms"] for x in lines if "micro" in x]
        assert all(len(h) == 2 for h in hops)
        st = subprocess.run(exe + ["status", "--next-url", f"http://127.0.0.1:{p1}", "--token", TOKEN, "--log", "json"], capture_output=True, text=True, timeout=60)
        assert st.returncode == 0, st.stderr[-2000:]
        chain = json.loads(st.stdout)["chain"]
        assert [c["opt_steps"] for c in chain] == [8, 8] and chain[0]["next_url"] == f"http://127.0.0.1:{p2}"
        d = subprocess.run(exe + ["doctor", "--next-url", f"http://127.0.0.1:{p1}", "--token", TOKEN], capture_output=True, text=True, timeout=60)
        assert d.returncode == 0 and json.loads(d.stdout)["next"]["ok"] is True
        bad = subprocess.run(exe + ["doctor", "--next-url", f"http://127.0.0.1:{p1}", "--token", "wrong"], capture_output=True, text=True, timeout=60)
        assert bad.returncode == 1 and "401" in bad.stdout
        metrics["cli_3process_toy"] = {"steps": 8, "grad_accum": 2, "loss_first_micro": losses[0], "loss_last_micro": losses[-1]}
    finally:
        for p in procs:
            p.terminate()
            p.wait(10)


def test_tunnel_url_parsing_and_missing_binary():
    from split_lora import tunnel

    line = "2026-12-13T10:00:00Z INF |  https://quiet-river-tea-bold.trycloudflare.com                    |"
    assert tunnel.parse_url(line) == "https://quiet-river-tea-bold.trycloudflare.com"
    assert tunnel.parse_url("INF Starting tunnel") is None
    with pytest.raises(tunnel.TunnelError, match="(?i)install"):
        tunnel.find_binary("cloudflared-definitely-missing-xyz")


def test_jsonl_labels_mask_prompt_and_shift(tmp_path):
    from split_lora.data import JsonlBatches

    class Tok:
        eos_token_id = 99
        pad_token_id = 0

        def __call__(self, s, add_special_tokens=True):
            return {"input_ids": [ord(c) - 96 for c in s]}

    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps({"prompt": "ab", "completion": "cd"}) + "\n" + json.dumps({"text": "xyz"}) + "\n")
    data = JsonlBatches(Tok(), p, batch=2, max_len=16, seed=0)
    ids, lab = data(0)
    rows = {tuple(r[r != 0]) for r in ids}
    assert (1, 2, 3, 4) in rows and (24, 25) in rows  # ids drop the last token
    r = [i for i in range(2) if ids[i, 0] == 1][0]
    assert lab[r].tolist() == [-100, 3, 4, 99]  # prompt masked, shifted, eos supervised
    r2 = 1 - r
    assert lab[r2].tolist() == [25, 26, -100, -100]  # right padding is ignored


def test_hops_report_self_time_and_names():
    """Each hop splits its own compute from the downstream round trip, so the demo can show per-machine time and network."""
    ch = Chain([(0, 2), (2, 4), (4, 6)], ["torch"] * 3, toy_make)
    try:
        for i, srv in enumerate(ch.servers):
            srv.node.name = f"m{i + 1}"
        ids, lab = batch(0)
        st = ch.head.train_micro(ids, lab)
        h1, h2 = st["hops"]
        assert (h1["name"], h2["name"]) == ("m1", "m2")
        assert 0 <= h1["self_ms"] <= h1["server_ms"] and h2["self_ms"] == h2["server_ms"]
        assert h1["server_ms"] >= h1["self_ms"] + h2["server_ms"] - 0.05  # middle stage's total includes the last stage (2-decimal rounding)
    finally:
        ch.close()


def test_runbook_validates_cut_and_lists_every_machine():
    import contextlib
    import io

    from split_lora.cli import main

    def runbook(*argv: str) -> dict:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["runbook", "--relay-host", "m.local", "--gpu-url", "https://x.trycloudflare.com", "--log", "json", *argv])
        return json.loads(buf.getvalue())

    with pytest.raises(SystemExit, match="does not chain"):
        main(["runbook", "--cut", "0:20,21:42,42:64", "--log", "json"])
    manual = runbook("--preset", "qwen27b-3node")
    assert [s["machine"] for s in manual["steps"]] == ["Kaggle", "Mauro", "Smoke"]
    assert "--next-url https://x.trycloudflare.com" in manual["steps"][1]["commands"][-1]
    assert "--next-url http://m.local:8788" in manual["steps"][2]["commands"][-1]
    pull = runbook("--flow", "pull")
    assert [s["machine"] for s in pull["steps"]] == ["Kaggle", "Mauro", "Smoke"]
    assert "--agent" in pull["steps"][0]["commands"][-1] and "split-lora share" in pull["steps"][1]["commands"][-1]
    assert "split-lora pull http://m.local:8788 https://x.trycloudflare.com " in pull["steps"][2]["commands"][-1] and "--cuts 21,42" in pull["steps"][2]["commands"][-1]


def test_setup_saves_the_token_and_commands_read_it(tmp_path, monkeypatch):
    import argparse

    from split_lora import cli, config

    monkeypatch.setenv("SPLIT_LORA_CONFIG", str(tmp_path / "cfg" / "config.json"))
    monkeypatch.delenv("SPLIT_LORA_TOKEN", raising=False)
    none = argparse.Namespace(token=None)
    with pytest.raises(SystemExit, match="split-lora setup"):
        cli._token(none)
    cli.main(["setup", "--name", "smoke", "--mem", "8G"])
    cfg = config.load()
    assert cfg["name"] == "smoke" and cfg["mem"] == 8.0 and len(cfg["token"]) >= 16
    assert (config.path().stat().st_mode & 0o777) == 0o600
    assert cli._token(none) == cfg["token"] and cli._my_name(None) == "smoke" and cli._my_mem(None, "mlx") == 8.0
    cli.main(["setup", "--token", "shared-token-from-the-first-mac"])  # joining machine: keeps name and mem
    assert config.load() == {"token": "shared-token-from-the-first-mac", "name": "smoke", "mem": 8.0}
    assert cli._token(argparse.Namespace(token="flag-wins")) == "flag-wins"
    assert [cli._peer_url(u) for u in ("mauro-mac.local", "10.0.0.5:9000", "https://x.trycloudflare.com/", "10.110.0.9.local")] == [
        "http://mauro-mac.local:8788", "http://10.0.0.5:9000", "https://x.trycloudflare.com", "http://10.110.0.9:8788"]


def test_mlx_linear_attention_trains_on_the_differentiable_path():
    """mlx_lm picks a Metal kernel without a vjp for these layers in eval mode; training passes must flip them to train mode."""
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    from mlx_lm.models.cache import ArraysCache

    from split_lora.stages.mlx_backend import MLXLMSegment

    class Linear:
        is_linear = True
        training = False

        def __init__(self):
            self.modes = []

        def train(self, mode=True):
            self.training = mode

        def __call__(self, h, mask=None, cache=None):
            self.modes.append(self.training)
            return h

    layer, h = Linear(), mx.zeros((1, 4, 8))
    MLXLMSegment._call_layer(None, layer, h, None)  # forward_train / backward / eval_loss: no cache
    MLXLMSegment._call_layer(None, layer, h, ArraysCache(size=2))  # cached generation keeps the fast kernel
    MLXLMSegment._call_layer(None, layer, h, None)
    assert layer.modes == [True, False, True]
