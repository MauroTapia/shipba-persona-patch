"""Executable definition of RFC-03: split-layer LoRA over real HTTP == single node.

Run from this directory:

    python -m unittest test_split_lora.py -v

Every measured number is printed and also written to ``test_metrics.json``.
"""

from __future__ import annotations

import copy
import json
import os
import py_compile
import statistics
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# all stages share one CPU in the tests; without this, 3 torch processes x 8 threads thrash
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
from torch import nn  # noqa: E402

import memory_calculator as mc  # noqa: E402
import protocol  # noqa: E402
from model_parts import (  # noqa: E402
    FullModel,
    Stage0,
    Stage1,
    ToyConfig,
    lora_params,
    make_batch,
    make_optimizer,
    param_counts,
)
from stage0_client import Stage0Trainer, Stage1Client  # noqa: E402
from stage1_server import (  # noqa: E402
    Stage1Service,
    build_toy_middle_service,
    build_toy_service,
    serve_in_thread,
)

try:
    import transformers  # noqa: F401

    HAVE_HF = True
except ImportError:  # pragma: no cover
    HAVE_HF = False

torch.set_num_threads(1)  # deterministic CPU reductions across both sides
METRICS: dict = {}
CFG = ToyConfig(vocab_size=64, d_model=32, n_layers=4, n_heads=4, d_ff=64, max_seq=32, lora_r=4, lora_alpha=8.0, lora_b_init_std=0.02, seed=1234)
K = 2
B, T = 4, 16
LR = 1e-2
N_STEPS = 5


def _report(key: str, value) -> None:
    METRICS[key] = value
    print(f"\n[metric] {key} = {json.dumps(value)}", flush=True)


def tearDownModule() -> None:
    METRICS["torch"] = torch.__version__
    with open(HERE / "test_metrics.json", "w") as f:
        json.dump(METRICS, f, indent=1, sort_keys=True)


def _grads(module: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.grad.detach().clone() for n, p in lora_params(module).items()}


def _max_diff(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    assert set(a) == set(b), (sorted(set(a) ^ set(b)))[:5]
    return max(float((a[k].double() - b[k].double()).abs().max()) for k in a)


def _max_abs(a: dict[str, torch.Tensor]) -> float:
    return max(float(v.abs().max()) for v in a.values())


class _Split:
    """Stage 1 server on localhost in a thread + Stage 0 trainer pointing at it."""

    def __init__(self, cfg: ToyConfig = CFG, k: int = K, wire: str = "fp32", lr: float = LR):
        self.service = build_toy_service(cfg, k, lr)
        self.server, _ = serve_in_thread(self.service, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.trainer = Stage0Trainer(Stage0(cfg, k), self.url, cfg.fingerprint(), lr, wire)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _single_node_run(cfg: ToyConfig, steps: int) -> tuple[list[float], FullModel]:
    full = FullModel(cfg)
    opt = make_optimizer(lora_params(full).values(), LR)
    losses = []
    for s in range(steps):
        ids, labels = make_batch(cfg, B, T, s)
        loss = full(ids, labels)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss))
    return losses, full


def _split_run(wire: str, steps: int) -> tuple[list[float], dict[str, torch.Tensor], list]:
    sp = _Split(wire=wire)
    try:
        losses, stats = [], []
        for s in range(steps):
            ids, labels = make_batch(CFG, B, T, s)
            st = sp.trainer.train_step(ids, labels)
            losses.append(st.loss)
            stats.append(st)
        weights = {n: p.detach().clone() for n, p in lora_params(sp.trainer.stage0).items()}
        weights.update({n: p.detach().clone() for n, p in lora_params(sp.service.stage1).items()})
        return losses, weights, stats
    finally:
        sp.close()


# ---------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------


class TestProtocol(unittest.TestCase):
    def test_roundtrip_fp32_exact_and_labels(self) -> None:
        rng = np.random.default_rng(0)
        h = rng.normal(size=(2, 8, 16)).astype(np.float32)
        labels = rng.integers(0, 50000, size=(2, 8)).astype(np.int64)
        out, meta = protocol.decode(protocol.encode({"h": h, "labels": labels}, {"step": True, "loss": 1.5}, wire="fp32"))
        self.assertTrue(np.array_equal(out["h"], h))
        self.assertTrue(np.array_equal(out["labels"], labels))
        self.assertEqual(out["labels"].dtype, np.int64)
        self.assertEqual(meta, {"step": True, "loss": 1.5})

    def test_fp16_wire_casts_floats_only(self) -> None:
        h = np.linspace(-3, 3, 2 * 4 * 8, dtype=np.float32).reshape(2, 4, 8)
        labels = np.arange(8, dtype=np.int64).reshape(2, 4)
        out, _ = protocol.decode(protocol.encode({"h": h, "labels": labels}, wire="fp16"))
        self.assertEqual(out["h"].dtype, np.float16)
        self.assertEqual(out["labels"].dtype, np.int64)
        self.assertTrue(np.array_equal(out["h"], h.astype(np.float16)))

    def test_payload_size_is_exact(self) -> None:
        shape = (1, 256, 5120)
        frame = protocol.encode({"h": np.zeros(shape, np.float32)}, wire="fp16")
        payload = protocol.payload_bytes(shape, "fp16")
        self.assertEqual(payload, 2_621_440)
        overhead = len(frame) - payload
        _report("protocol_fp16_frame_bytes_B1_T256_D5120", {"payload": payload, "frame": len(frame), "header_overhead": overhead})
        self.assertLess(overhead, 512)

    def test_rejects_bad_frames(self) -> None:
        good = protocol.encode({"h": np.ones((2, 2), np.float32)})
        with self.assertRaises(protocol.ProtocolError):
            protocol.decode(b"XXXX" + good[4:])
        with self.assertRaises(protocol.ProtocolError):
            protocol.decode(good[:-1])
        with self.assertRaises(protocol.ProtocolError):
            protocol.encode({"h": np.ones(2)}, wire="bf8")


# ---------------------------------------------------------------------------
# a) gradient parity, b) 5-step AdamW parity, c) fp16 wire, d) split shape
# ---------------------------------------------------------------------------


class TestSplitParity(unittest.TestCase):
    def test_a_gradient_parity_over_http_fp32(self) -> None:
        ids, labels = make_batch(CFG, B, T, 0)
        full = FullModel(CFG)
        loss_full = full(ids, labels)
        loss_full.backward()
        g_full = _grads(full)

        sp = _Split(wire="fp32")
        try:
            st = sp.trainer.train_step(ids, labels, step=False)
            g_split = _grads(sp.trainer.stage0)
            g_split.update(_grads(sp.service.stage1))
        finally:
            sp.close()
        diff = _max_diff(g_full, g_split)
        n0 = len(lora_params(sp.trainer.stage0))
        n1 = len(lora_params(sp.service.stage1))
        _report(
            "a_grad_parity_fp32",
            {
                "max_abs_diff": diff,
                "max_abs_grad": _max_abs(g_full),
                "loss_single": float(loss_full),
                "loss_split": st.loss,
                "lora_tensors_stage0": n0,
                "lora_tensors_stage1": n1,
            },
        )
        self.assertEqual(n0 + n1, len(g_full))
        self.assertGreater(_max_abs({k: v for k, v in g_full.items() if "lora_A" in k}), 0.0)
        self.assertLess(diff, 1e-5)
        self.assertLess(abs(float(loss_full) - st.loss), 1e-5)

    def test_b_five_step_adamw_parity_fp32(self) -> None:
        loss_single, full = _single_node_run(CFG, N_STEPS)
        loss_split, w_split, stats = _split_run("fp32", N_STEPS)
        w_full = {n: p.detach().clone() for n, p in lora_params(full).items()}
        wdiff = _max_diff(w_full, w_split)
        ldiff = max(abs(a - b) for a, b in zip(loss_single, loss_split))
        _report(
            "b_five_step_fp32",
            {"loss_single": loss_single, "loss_split": loss_split, "max_loss_diff": ldiff, "max_weight_diff": wdiff, "opt_steps_server": stats[-1].opt_step},
        )
        self.assertEqual(stats[-1].opt_step, N_STEPS)
        self.assertLess(ldiff, 1e-5)
        self.assertLess(wdiff, 1e-5)
        self.assertLess(loss_single[-1], loss_single[0])

    def test_c_fp16_wire_drift(self) -> None:
        ids, labels = make_batch(CFG, B, T, 0)
        full = FullModel(CFG)
        full(ids, labels).backward()
        g_full = _grads(full)
        sp = _Split(wire="fp16")
        try:
            sp.trainer.train_step(ids, labels, step=False)
            g16 = _grads(sp.trainer.stage0)
            g16.update(_grads(sp.service.stage1))
        finally:
            sp.close()
        gdiff = _max_diff(g_full, g16)
        rel = gdiff / _max_abs(g_full)
        loss32, _, _ = _split_run("fp32", N_STEPS)
        loss16, w16, _ = _split_run("fp16", N_STEPS)
        _, full5 = _single_node_run(CFG, N_STEPS)
        wdiff16 = _max_diff({n: p.detach() for n, p in lora_params(full5).items()}, w16)
        ldiff = max(abs(a - b) for a, b in zip(loss32, loss16))
        _report(
            "c_fp16_wire",
            {
                "grad_max_abs_diff": gdiff,
                "grad_rel_to_max_grad": rel,
                "loss_fp32": loss32,
                "loss_fp16": loss16,
                "max_loss_diff": ldiff,
                "max_weight_diff_after_5_steps": wdiff16,
            },
        )
        self.assertLess(rel, 1e-2)
        self.assertLess(ldiff, 1e-2)
        self.assertLess(loss16[-1], loss16[0])

    def test_d_split_shape(self) -> None:
        full, s0, s1 = FullModel(CFG), Stage0(CFG, K), Stage1(CFG, K)
        pf, p0, p1 = param_counts(full), param_counts(s0), param_counts(s1)
        self.assertEqual(p0["total"] + p1["total"], pf["total"])
        self.assertEqual(p0["trainable"] + p1["trainable"], pf["trainable"])
        self.assertEqual(len(s0.layers), CFG.n_layers // 2)
        self.assertEqual(len(s1.layers), CFG.n_layers // 2)
        self.assertEqual(p0["trainable"], p1["trainable"])
        # identical bytes: deterministic per-module init
        sd_full = full.state_dict()
        for part in (s0, s1):
            for n, v in part.state_dict().items():
                self.assertTrue(torch.equal(v, sd_full[n]), n)
        _report(
            "d_split_shape",
            {
                "layers": {"full": CFG.n_layers, "stage0": len(s0.layers), "stage1": len(s1.layers)},
                "params_total": {"full": pf["total"], "stage0": p0["total"], "stage1": p1["total"]},
                "stage0_share_total": p0["total"] / pf["total"],
                "lora_params": {"full": pf["trainable"], "stage0": p0["trainable"], "stage1": p1["trainable"]},
            },
        )


class TestSplitExtras(unittest.TestCase):
    def test_gradient_accumulation_matches_mean_loss(self) -> None:
        (i0, l0), (i1, l1) = make_batch(CFG, B, T, 10), make_batch(CFG, B, T, 11)
        full = FullModel(CFG)
        opt = make_optimizer(lora_params(full).values(), LR)
        (0.5 * full(i0, l0) + 0.5 * full(i1, l1)).backward()
        opt.step()
        sp = _Split()
        try:
            sp.trainer.train_step(i0, l0, step=False, loss_scale=0.5)
            st = sp.trainer.train_step(i1, l1, step=True, loss_scale=0.5)
            w = {n: p.detach() for n, p in lora_params(sp.trainer.stage0).items()}
            w.update({n: p.detach() for n, p in lora_params(sp.service.stage1).items()})
        finally:
            sp.close()
        diff = _max_diff({n: p.detach() for n, p in lora_params(full).items()}, w)
        _report("grad_accum_2_micro_weight_diff", diff)
        self.assertEqual(st.opt_step, 1)
        self.assertLess(diff, 1e-5)

    def test_three_way_relay_parity(self) -> None:
        k1, k2 = 1, 3
        tail = build_toy_service(CFG, k2, LR)
        srv_t, _ = serve_in_thread(tail)
        mid = build_toy_middle_service(CFG, k1, k2, f"http://127.0.0.1:{srv_t.server_address[1]}", LR)
        srv_m, _ = serve_in_thread(mid)
        trainer = Stage0Trainer(Stage0(CFG, k1), f"http://127.0.0.1:{srv_m.server_address[1]}", CFG.fingerprint(), LR)
        try:
            ids, labels = make_batch(CFG, B, T, 0)
            full = FullModel(CFG)
            full(ids, labels).backward()
            trainer.train_step(ids, labels, step=False)
            g = _grads(trainer.stage0)
            g.update(_grads(mid.stage1))
            g.update(_grads(tail.stage1))
            gdiff = _max_diff(_grads(full), g)
            for p in lora_params(trainer.stage0).values():
                p.grad = None
            for svc in (mid, tail):
                svc.opt.zero_grad(set_to_none=True)
            loss_single, full5 = _single_node_run(CFG, 3)
            loss3 = [trainer.train_step(*make_batch(CFG, B, T, s)).loss for s in range(3)]
            w = {n: p.detach() for n, p in lora_params(trainer.stage0).items()}
            w.update({n: p.detach() for n, p in lora_params(mid.stage1).items()})
            w.update({n: p.detach() for n, p in lora_params(tail.stage1).items()})
            wdiff = _max_diff({n: p.detach() for n, p in lora_params(full5).items()}, w)
        finally:
            for s in (srv_m, srv_t):
                s.shutdown()
                s.server_close()
        _report(
            "three_way_relay",
            {
                "layers": [[0, k1], [k1, k2], [k2, CFG.n_layers]],
                "grad_max_abs_diff": gdiff,
                "loss_single": loss_single,
                "loss_3way": loss3,
                "weight_diff_3_steps": wdiff,
                "tail_opt_steps": tail.opt_steps,
            },
        )
        self.assertLess(gdiff, 1e-5)
        self.assertLess(wdiff, 1e-5)
        self.assertEqual(tail.opt_steps, 3)

    def test_fingerprint_mismatch_is_409(self) -> None:
        sp = _Split()
        try:
            bad = Stage0Trainer(Stage0(CFG, K), sp.url, "not-the-same", LR)
            with self.assertRaises(Exception) as cm:
                bad.train_step(*make_batch(CFG, B, T, 0))
            self.assertIn("409", str(cm.exception))
            self.assertTrue(Stage1Client(sp.url).health()["ok"])
        finally:
            sp.close()


class TestCLI(unittest.TestCase):
    """The exact commands from the RUNBOOK, as subprocesses on localhost."""

    def _server(self, *args: str):
        import subprocess

        p = subprocess.Popen([sys.executable, str(HERE / "stage1_server.py"), "--port", "0", *args], stdout=subprocess.PIPE, text=True, cwd=HERE)
        line = json.loads(p.stdout.readline())
        return p, line["listening"]

    def _client(self, url: str, *args: str) -> list[dict]:
        import subprocess

        out = subprocess.run(
            [sys.executable, str(HERE / "stage0_client.py"), "--url", url, *args], capture_output=True, text=True, cwd=HERE, timeout=300, check=True
        )
        return [json.loads(x) for x in out.stdout.splitlines() if x.startswith('{"step"')]

    def test_cli_two_way_and_three_way(self) -> None:
        common = ["--n-layers", "6", "--lora-b-init-std", "0.02"]
        procs = []
        try:
            p, url = self._server(*common, "--split-k", "3")
            procs.append(p)
            two = self._client(url, *common, "--split-k", "3", "--steps", "30", "--wire", "fp16", "--grad-accum", "2")
            pt, url_t = self._server(*common, "--split-k", "4")
            procs.append(pt)
            pm, url_m = self._server(*common, "--role", "middle", "--split-k", "2", "--split-k2", "4", "--downstream", url_t, "--wire", "fp16")
            procs.append(pm)
            three = self._client(url_m, *common, "--split-k", "2", "--steps", "30", "--wire", "fp16")
        finally:
            for p in procs:
                p.terminate()
                p.wait()
                p.stdout.close()
        l2, l3 = [r["loss"] for r in two], [r["loss"] for r in three]
        _report(
            "cli_toy_30_steps_fp16",
            {
                "two_way_loss_first_last": [l2[0], l2[-1]],
                "three_way_loss_first_last": [l3[0], l3[-1]],
                "two_way_median_rtt_ms": statistics.median(r["rtt_ms"] for r in two),
                "three_way_median_rtt_ms": statistics.median(r["rtt_ms"] for r in three),
            },
        )
        self.assertEqual(len(two), 30)
        self.assertEqual(two[-1]["opt_step"], 30)
        self.assertLess(l2[-1], l2[0])
        self.assertLess(l3[-1], l3[0])


@unittest.skipUnless(HAVE_HF, "transformers not installed")
class TestHFCLI(unittest.TestCase):
    """HF backend through the real CLIs, on a tiny random checkpoint saved to disk."""

    def test_hf_cli_split_and_single(self) -> None:
        import subprocess

        with tempfile.TemporaryDirectory() as d:
            _tiny_hf("qwen2", False, "sdpa").save_pretrained(d, safe_serialization=True)
            common = ["--backend", "hf", "--model", d, "--split-k", "2", "--lora-r", "4", "--lora-alpha", "8", "--dtype", "float32", "--lr", "1e-3", "--grad-ckpt"]
            srv = subprocess.Popen([sys.executable, str(HERE / "stage1_server.py"), "--port", "0", *common], stdout=subprocess.PIPE, text=True, cwd=HERE)
            try:
                url = json.loads(srv.stdout.readline())["listening"]
                out = subprocess.run(
                    [sys.executable, str(HERE / "stage0_client.py"), "--url", url, *common, "--steps", "8", "--batch", "2", "--seq", "16", "--wire", "fp16"],
                    capture_output=True,
                    text=True,
                    cwd=HERE,
                    timeout=300,
                    check=True,
                )
            finally:
                srv.terminate()
                srv.wait()
                srv.stdout.close()
            split = [json.loads(x)["loss"] for x in out.stdout.splitlines() if x.startswith('{"step"')]
            single = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "train_single.py"),
                    "--model",
                    d,
                    "--dtype",
                    "float32",
                    "--steps",
                    "8",
                    "--batch",
                    "2",
                    "--seq",
                    "16",
                    "--lora-r",
                    "4",
                    "--lora-alpha",
                    "8",
                    "--lr",
                    "1e-3",
                ],
                capture_output=True,
                text=True,
                cwd=HERE,
                timeout=300,
                check=True,
            )
            single_l = [json.loads(x)["loss"] for x in single.stdout.splitlines() if x.startswith('{"step"')]
        diff = max(abs(a - b) for a, b in zip(split, single_l))
        _report("hf_cli_tiny_qwen2_fp16_wire_vs_single", {"split_losses": split, "single_losses": single_l, "max_loss_diff": diff})
        self.assertEqual(len(split), 8)
        self.assertLess(split[-1], split[0])
        self.assertLess(diff, 1e-2)


class _EchoStage(nn.Module):
    """Near-zero compute Stage 1, to time the HTTP + framing path alone."""

    def __init__(self):
        super().__init__()
        self.lora_A = nn.Parameter(torch.ones(()))

    def forward(self, h: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return (h * self.lora_A).mean()


class TestHttpTiming(unittest.TestCase):
    def test_localhost_round_trip_ms(self) -> None:
        svc = Stage1Service(_EchoStage(), "echo", lr=0.0)
        srv, _ = serve_in_thread(svc)
        cli = Stage1Client(f"http://127.0.0.1:{srv.server_address[1]}")
        out = {}
        try:
            for wire in ("fp16", "fp32"):
                for shape in ((1, 256, 5120), (1, 256, 3584)):
                    h = np.random.default_rng(0).normal(size=shape).astype(np.float32)
                    frame = protocol.encode({"h": h, "labels": np.zeros(shape[:2], np.int64)}, {"wire": wire, "step": False}, wire=wire)
                    times = []
                    for i in range(25):
                        t0 = time.perf_counter()
                        resp = cli.post_step(frame)
                        protocol.decode(resp)
                        if i >= 5:
                            times.append((time.perf_counter() - t0) * 1e3)
                    out[f"{wire}_{'x'.join(map(str, shape))}"] = {
                        "median_ms": statistics.median(times),
                        "min_ms": min(times),
                        "bytes_up": len(frame),
                        "bytes_down": len(resp),
                        "n": len(times),
                    }
        finally:
            srv.shutdown()
            srv.server_close()
        _report("http_localhost_round_trip_echo", out)
        # toy-model full step over HTTP, for reference
        sp = _Split()
        try:
            stats = [sp.trainer.train_step(*make_batch(CFG, B, T, s)) for s in range(15)][5:]
        finally:
            sp.close()
        _report(
            "http_localhost_toy_step",
            {
                "median_rtt_ms": statistics.median(s.rtt_ms for s in stats),
                "median_server_ms": statistics.median(s.server_ms for s in stats),
                "bytes_up": stats[0].bytes_up,
                "bytes_down": stats[0].bytes_down,
            },
        )
        self.assertTrue(all(v["median_ms"] > 0 for v in out.values()))


# ---------------------------------------------------------------------------
# memory calculator
# ---------------------------------------------------------------------------


class TestMemoryCalculator(unittest.TestCase):
    def test_param_counts_match_model_cards(self) -> None:
        for m in mc.MODELS:
            calc = mc.model_params(m)["total"] / 1e9
            self.assertLess(abs(calc - m.published_params_b) / m.published_params_b, 0.01, m.name)

    def test_lora_formula_by_hand_qwen7b_r8(self) -> None:
        m = next(x for x in mc.MODELS if x.name == "Qwen2.5-7B")
        d, f, kv = 3584, 18944, 512
        per_layer = 8 * ((d + d) + (d + kv) + (d + kv) + (d + d) + (d + f) + (d + f) + (f + d))
        self.assertEqual(mc.lora_params_per_layer(m, 8), per_layer)
        self.assertEqual(m.kv_dim, kv)

    def test_wire_bytes(self) -> None:
        self.assertEqual(mc.wire_bytes(1, 256, 5120, "fp16"), 2_621_440)
        self.assertEqual(mc.wire_bytes(1, 256, 5120, "fp32"), 5_242_880)

    def test_key_verdicts(self) -> None:
        rep = mc.compute(1, 256, 16)
        by = {e["config"]["name"]: e for e in rep["models"]}

        def sc(name, quant, n, plan, ckpt=True):
            return next(s for s in by[name]["scenarios"] if s["quant"] == quant and s["n_devices"] == n and s["plan"] == plan and s["grad_ckpt"] == ckpt)

        self.assertEqual(sc("Qwen2.5-7B", "bf16", 1, "single")["mac16"], "OOM")
        self.assertEqual(sc("Qwen2.5-7B", "bf16", 2, "even")["mac16"], "FITS")
        self.assertEqual(sc("Qwen2.5-32B", "q4", 1, "single")["t4"], "OOM")
        self.assertEqual(sc("Qwen2.5-32B", "q4", 3, "balanced")["mac16"], "FITS")
        for e in rep["models"]:
            for s in e["scenarios"]:
                if s["plan"] == "balanced":
                    even = next(
                        x
                        for x in e["scenarios"]
                        if x["quant"] == s["quant"] and x["grad_ckpt"] == s["grad_ckpt"] and x["n_devices"] == s["n_devices"] and x["plan"] == "even"
                    )
                    self.assertLessEqual(s["max_device_gib"], even["max_device_gib"] + 1e-9)


# ---------------------------------------------------------------------------
# MLX Stage 0
# ---------------------------------------------------------------------------


class TestStage0MLX(unittest.TestCase):
    def test_compiles_and_import_guard(self) -> None:
        py_compile.compile(str(HERE / "stage0_mlx.py"), doraise=True)
        import stage0_mlx

        if not stage0_mlx.MLX_AVAILABLE:
            with self.assertRaises(RuntimeError):
                stage0_mlx.Stage0MLX(CFG, K)
        _report("mlx_available", stage0_mlx.MLX_AVAILABLE)

    @staticmethod
    def _mlx_parity_on(stage0_mlx, dev) -> dict:
        """Forward + VJP of MLX Stage 0 on ``dev`` against PyTorch CPU Stage 0."""
        import mlx.core as mx

        prev = mx.default_device()
        mx.set_default_device(dev)
        try:
            ids, labels = make_batch(CFG, B, T, 0)
            s0 = Stage0(CFG, K)
            st = stage0_mlx.Stage0MLX(CFG, K, {n: p.detach().numpy() for n, p in s0.named_parameters()})
            h = st.forward(ids.numpy())
            shape_ok = tuple(h.shape) == (B, T, CFG.d_model)
            h_t = s0(ids)
            h_ref = h_t.detach().numpy()
            fwd = float(np.abs(np.array(h) - h_ref).max())
            g = torch.randn(h_t.shape, generator=torch.Generator().manual_seed(0))
            h_t.backward(g)
            grads = dict(zip(st.lora_names, (np.array(x) for x in st.grads(ids.numpy(), g.numpy()))))
            lp = lora_params(s0)
            gd = max(float(np.abs(grads[n] - p.grad.numpy()).max()) for n, p in lp.items())
            gmax = max(float(p.grad.abs().max()) for p in lp.values())
            # relative = max abs diff / max abs reference of that tensor (or of H_K)
            fwd_rel = fwd / float(np.abs(h_ref).max())
            gd_rel = max(
                float(np.abs(grads[n] - p.grad.numpy()).max()) / float(np.abs(p.grad.numpy()).max())
                for n, p in lp.items()
            )
        finally:
            mx.set_default_device(prev)
        return {
            "device": str(dev),
            "shape_ok": shape_ok,
            "fwd_max_abs_diff": fwd,
            "fwd_rel_diff": fwd_rel,
            "grad_max_abs_diff": gd,
            "grad_max_abs": gmax,
            "grad_worst_tensor_rel_diff": gd_rel,
        }

    @staticmethod
    def _metal_matmul_probe() -> dict:
        """Single 64x64 fp32 matmul on Metal GPU and MLX CPU vs float64."""
        import mlx.core as mx

        rng = np.random.default_rng(0)
        a = rng.standard_normal((64, 64)).astype(np.float32)
        b = rng.standard_normal((64, 64)).astype(np.float32)
        ref = a.astype(np.float64) @ b.astype(np.float64)
        prev = mx.default_device()
        out = {}
        try:
            for name, dev in (("metal_gpu", mx.gpu), ("mlx_cpu", mx.cpu)):
                mx.set_default_device(dev)
                c = np.array(mx.matmul(mx.array(a), mx.array(b))).astype(np.float64)
                out[name] = float(np.abs(c - ref).max())
        finally:
            mx.set_default_device(prev)
        out["torch_cpu"] = float(np.abs((torch.from_numpy(a) @ torch.from_numpy(b)).double().numpy() - ref).max())
        return out

    def test_mlx_shapes_and_vjp_parity(self) -> None:
        """MLX Stage 0 vs PyTorch Stage 0.

        (a) Strict parity (< 1e-4 abs) on the MLX **CPU** device: proves the
            ``stage0_mlx.py`` math and ``mx.vjp`` are the same computation as autograd.
        (b) If a Metal GPU exists, the same check on the GPU with a documented
            relative tolerance (< 2%). Apple Silicon Metal fp32 matmul is much less
            precise than CPU fp32 (see ``mlx_metal_matmul_probe`` and RFC-03), so an
            absolute 1e-4 bound is not meaningful on the GPU.
        """
        import stage0_mlx

        if not stage0_mlx.MLX_AVAILABLE:
            self.skipTest("mlx not installed (Apple Silicon only)")
        import mlx.core as mx

        cpu = self._mlx_parity_on(stage0_mlx, mx.cpu)
        out = {"mlx_cpu": cpu}
        self.assertTrue(cpu["shape_ok"])
        self.assertLess(cpu["fwd_max_abs_diff"], 1e-4)
        self.assertLess(cpu["grad_max_abs_diff"], 1e-4)

        if mx.metal.is_available():
            gpu = self._mlx_parity_on(stage0_mlx, mx.gpu)
            out["metal_gpu"] = gpu
            out["metal_gpu_rel_tolerance"] = 0.02
            out["matmul_probe_64x64_vs_fp64"] = self._metal_matmul_probe()
            self.assertTrue(gpu["shape_ok"])
            self.assertLess(gpu["fwd_rel_diff"], 0.02)
            self.assertLess(gpu["grad_worst_tensor_rel_diff"], 0.02)
        _report("mlx_vs_torch_stage0", out)


# ---------------------------------------------------------------------------
# Hugging Face splitter, tiny random configs (no downloads)
# ---------------------------------------------------------------------------


def _tiny_hf(kind: str, tied: bool = False, attn: str = "eager"):
    from transformers import AutoModelForCausalLM, LlamaConfig, Qwen2Config

    common = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=tied,
    )
    cfg = Qwen2Config(**common) if kind == "qwen2" else LlamaConfig(**common)
    cfg._attn_implementation = attn
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).float().eval()


def _hf_full_loss(model, ids, labels):
    logits = model(input_ids=ids).logits.float()
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))


@unittest.skipUnless(HAVE_HF, "transformers not installed")
class TestHFSplit(unittest.TestCase):
    def _parity(self, kind: str, attn: str, tied: bool = False, grad_ckpt: bool = False) -> dict:
        import hf_split

        ids = torch.randint(0, 128, (2, 12), generator=torch.Generator().manual_seed(1))
        labels = torch.roll(ids, -1, 1)
        ref = _tiny_hf(kind, tied, attn)
        all_layers = nn.ModuleDict({str(i): layer for i, layer in enumerate(ref.model.layers)})
        for p in ref.parameters():
            p.requires_grad_(False)
        hf_split.inject_lora(all_layers, 4, 8.0, seed=7, b_std=0.02)
        loss_ref = _hf_full_loss(ref, ids, labels)
        loss_ref.backward()
        g_ref = {n.replace("model.layers.", "layers."): p.grad for n, p in ref.named_parameters() if p.requires_grad}

        m = _tiny_hf(kind, tied, attn)
        s0, s1 = hf_split.split_model(m, 2, 4, 8.0, seed=7, b_std=0.02, grad_ckpt=grad_ckpt)
        h = s0(ids)
        h_cut = h.detach().requires_grad_(True)
        loss = s1(h_cut, labels)
        loss.backward()
        h.backward(h_cut.grad)
        g = {n: p.grad for n, p in list(s0.named_parameters()) + list(s1.named_parameters()) if p.requires_grad}
        return {"loss_diff": abs(float(loss) - float(loss_ref)), "grad_diff": _max_diff(g_ref, g), "n_lora_tensors": len(g)}

    def test_qwen2_and_llama_split_parity(self) -> None:
        out = {}
        for kind in ("qwen2", "llama"):
            for attn in ("eager", "sdpa"):
                r = self._parity(kind, attn)
                out[f"{kind}_{attn}"] = r
                self.assertEqual(r["n_lora_tensors"], 4 * 7 * 2)
                self.assertLess(r["loss_diff"], 1e-5)
                self.assertLess(r["grad_diff"], 1e-5)
        r = self._parity("qwen2", "sdpa", tied=True, grad_ckpt=True)
        out["qwen2_sdpa_tied_gradckpt"] = r
        self.assertLess(r["grad_diff"], 1e-5)
        _report("hf_split_parity", out)

    def test_load_stage_reads_only_its_tensors(self) -> None:
        import hf_split

        ids = torch.randint(0, 128, (2, 12), generator=torch.Generator().manual_seed(2))
        labels = torch.roll(ids, -1, 1)
        out = {}
        for tied in (False, True):
            m = _tiny_hf("qwen2", tied, "sdpa")
            with tempfile.TemporaryDirectory() as d:
                m.save_pretrained(d, safe_serialization=True)
                ref = copy.deepcopy(m)
                r0, r1 = hf_split.split_model(ref, 2, 4, 8.0, seed=7)
                with torch.no_grad():
                    loss_ref = float(r1(r0(ids), labels))
                s0, fp0, info0 = hf_split.load_stage(d, 0, 2, 4, 8.0, dtype="float32", seed=7)
                s1, fp1, info1 = hf_split.load_stage(d, 1, 2, 4, 8.0, dtype="float32", seed=7)
                loss = float(s1(s0(ids), labels))
                svc = Stage1Service(s1, fp1, lr=1e-3, info=info1)
                srv, _ = serve_in_thread(svc)
                try:
                    tr = Stage0Trainer(s0, f"http://127.0.0.1:{srv.server_address[1]}", fp0, 1e-3)
                    http_losses = [tr.train_step(ids, labels).loss for _ in range(3)]
                finally:
                    srv.shutdown()
                    srv.server_close()
            n_full = sum(p.numel() for p in m.parameters())
            n0 = sum(p.numel() for n, p in s0.named_parameters() if "lora_" not in n)
            n1 = sum(p.numel() for n, p in s1.named_parameters() if "lora_" not in n)
            self.assertEqual(fp0, fp1)
            self.assertLess(abs(loss - loss_ref), 1e-5)
            self.assertLess(abs(http_losses[0] - loss_ref), 1e-5)
            self.assertLess(http_losses[-1], http_losses[0])
            # each stage holds only its own base weights; tied case duplicates the embedding on stage 1
            self.assertEqual(n0 + n1, n_full + (128 * 64 if tied else 0))
            out[f"tied={tied}"] = {
                "loss_diff_vs_inprocess": abs(loss - loss_ref),
                "http_losses": http_losses,
                "base_params": {"full": n_full, "stage0": n0, "stage1": n1},
            }
        _report("hf_load_stage_from_disk", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
