"""Parity and end-to-end tests for the heterogeneous LoRA-DiLoCo spike.

Run from this directory:

    python3 -m unittest test_diloco_spike.py -v
"""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from adamw import AdamW
from client import CoordinatorClient
from coordinator import Coordinator, serve_in_thread
from outer_opt import aggregate_deltas, nesterov_update
from synthetic_task import build_task, mlx_layout_grads, validation_mse
from tensor_bridge import (
    canonical_to_mlx,
    dumps_state,
    loads_state,
    max_abs_diff,
    mlx_to_canonical,
    pytorch_to_canonical,
    pytorch_to_mlx,
)
from worker_mlx import build_parser as mlx_parser
from worker_mlx import run as run_mlx
from worker_pytorch import build_parser as pt_parser
from worker_pytorch import run as run_pt


def _peft_sample(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    rank, in_dim, out_dim = 4, 16, 8
    a = rng.normal(size=(rank, in_dim)).astype(np.float32)
    b = rng.normal(size=(out_dim, rank)).astype(np.float32)
    module = "model.layers.0.self_attn.q_proj"
    return {
        f"base_model.model.{module}.lora_A.default.weight": a,
        f"base_model.model.{module}.lora_B.default.weight": b,
    }


class TestTensorBridge(unittest.TestCase):
    def test_peft_mlx_roundtrip_and_shapes(self) -> None:
        peft = _peft_sample()
        canon = pytorch_to_canonical(peft)
        self.assertEqual(
            set(canon),
            {
                "model.layers.0.self_attn.q_proj.lora_A.weight",
                "model.layers.0.self_attn.q_proj.lora_B.weight",
            },
        )
        a = canon["model.layers.0.self_attn.q_proj.lora_A.weight"]
        b = canon["model.layers.0.self_attn.q_proj.lora_B.weight"]
        self.assertEqual(a.shape, (4, 16))  # (r, in)
        self.assertEqual(b.shape, (8, 4))  # (out, r)

        mlx = canonical_to_mlx(canon)
        self.assertEqual(mlx["model.layers.0.self_attn.q_proj.lora_a"].shape, (16, 4))  # (in, r)
        self.assertEqual(mlx["model.layers.0.self_attn.q_proj.lora_b"].shape, (4, 8))  # (r, out)
        np.testing.assert_allclose(mlx["model.layers.0.self_attn.q_proj.lora_a"], a.T)
        np.testing.assert_allclose(mlx["model.layers.0.self_attn.q_proj.lora_b"], b.T)

        restored = mlx_to_canonical(mlx)
        self.assertLess(max_abs_diff(restored, canon), 1e-6)

        again = mlx_to_canonical(pytorch_to_mlx(canon))
        self.assertLess(max_abs_diff(again, canon), 1e-6)

        # The other direction: MLX -> PEFT -> MLX.
        back_mlx = canonical_to_mlx(mlx_to_canonical(mlx))
        self.assertLess(max_abs_diff(back_mlx, mlx), 1e-6)

    def test_forward_and_fuse_delta_match(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.normal(size=(7, 16)).astype(np.float64)
        w0 = rng.normal(size=(8, 16)).astype(np.float64)
        a = rng.normal(size=(4, 16)).astype(np.float64)
        b = rng.normal(size=(8, 4)).astype(np.float64)
        scale = 0.5
        canon = {
            "block.lora_A.weight": a.astype(np.float32),
            "block.lora_B.weight": b.astype(np.float32),
        }
        mlx = canonical_to_mlx(canon)
        # Rebuild the factors from the bridge, in float64, so the check is
        # about the transpose convention and not about the float32 cast.
        lora_a = mlx["block.lora_a"].astype(np.float64)
        lora_b = mlx["block.lora_b"].astype(np.float64)
        # The bridge cast to float32. Compare using the float32 factors on
        # both forwards so both sides see the same rounding.
        a32 = canon["block.lora_A.weight"].astype(np.float64)
        b32 = canon["block.lora_B.weight"].astype(np.float64)
        y_pt = x @ w0.T + scale * (x @ a32.T @ b32.T)
        y_mlx = x @ w0.T + scale * ((x @ lora_a) @ lora_b)
        self.assertLess(float(np.max(np.abs(y_pt - y_mlx))), 1e-6)

        # mlx-lm fuse: (scale * lora_b.T) @ lora_a.T  ==  scale * B @ A
        delta_pt = scale * (b32 @ a32)
        delta_mlx = (scale * lora_b.T) @ lora_a.T
        self.assertLess(float(np.max(np.abs(delta_pt - delta_mlx))), 1e-6)
        self.assertEqual(delta_pt.shape, (8, 16))

    def test_npz_roundtrip_float32(self) -> None:
        canon = pytorch_to_canonical(_peft_sample(2))
        restored = loads_state(dumps_state(canon, dtype="float32"))
        self.assertLess(max_abs_diff(restored, canon), 1e-6)

    def test_mlx_grad_matches_pytorch(self) -> None:
        rng = np.random.default_rng(3)
        x = rng.normal(size=(11, 16)).astype(np.float64)
        y = rng.normal(size=(11, 8)).astype(np.float64)
        w0 = rng.normal(size=(8, 16)).astype(np.float64)
        a = rng.normal(size=(4, 16)).astype(np.float64)
        b = rng.normal(size=(8, 4)).astype(np.float64)
        scale = 1.0
        a_t = torch.tensor(a, requires_grad=True)
        b_t = torch.tensor(b, requires_grad=True)
        x_t = torch.tensor(x)
        y_t = torch.tensor(y)
        w_t = torch.tensor(w0)
        pred = x_t @ w_t.T + scale * (x_t @ a_t.T @ b_t.T)
        loss = torch.mean((pred - y_t) ** 2)
        loss.backward()
        assert a_t.grad is not None and b_t.grad is not None
        canon = {"block.lora_A.weight": a.astype(np.float32), "block.lora_B.weight": b.astype(np.float32)}
        mlx = canonical_to_mlx(canon)
        # Gradients of the float64 tensors, compared after the same transpose
        # the bridge applies. Recompute MLX-layout grads from the float64
        # factors (the transpose of the float64 PEFT matrices).
        g_a, g_b = mlx_layout_grads(x, y, w0, a.T, b.T, scale, out_dtype=np.float64)
        self.assertLess(float(np.max(np.abs(g_a - a_t.grad.numpy().T))), 1e-6)
        self.assertLess(float(np.max(np.abs(g_b - b_t.grad.numpy().T))), 1e-6)
        # And the bridge's own transpose of those factors matches a.T / b.T
        # up to the float32 cast used on the wire.
        np.testing.assert_allclose(mlx["block.lora_a"], a.astype(np.float32).T, atol=1e-6)
        np.testing.assert_allclose(mlx["block.lora_b"], b.astype(np.float32).T, atol=1e-6)

    def test_numpy_adamw_matches_torch_one_step(self) -> None:
        rng = np.random.default_rng(4)
        p0 = rng.normal(size=(3, 5)).astype(np.float32)
        g0 = rng.normal(size=(3, 5)).astype(np.float32)
        lr = 0.05
        wd = 0.01
        torch_p = torch.nn.Parameter(torch.from_numpy(p0.copy()))
        opt = torch.optim.AdamW([torch_p], lr=lr, weight_decay=wd, foreach=False)
        torch_p.grad = torch.from_numpy(g0.copy())
        opt.step()
        numpy_opt = AdamW([p0], lr=lr, weight_decay=wd)
        stepped = numpy_opt.step([p0], [g0])[0]
        self.assertLess(float(np.max(np.abs(stepped - torch_p.detach().numpy()))), 1e-6)


class TestOuterOptimizer(unittest.TestCase):
    def test_nesterov_matches_hand_formula(self) -> None:
        theta = {"w": np.array([[0.0, 0.0]], dtype=np.float64)}
        delta = {"w": np.array([[1.0, -2.0]], dtype=np.float64)}
        lr = 0.5
        mu = 0.9
        theta1, vel1 = nesterov_update(theta, {}, delta, lr=lr, momentum=mu)
        # v = μ*0 + Δ = Δ
        # θ = θ - η (μ v + Δ) = -0.5 * 1.9 * Δ
        expected = -0.95 * delta["w"]
        np.testing.assert_allclose(vel1["w"], delta["w"])
        np.testing.assert_allclose(theta1["w"], expected, atol=1e-12)

        delta2 = {"w": np.array([[0.5, 0.25]], dtype=np.float64)}
        theta2, vel2 = nesterov_update(theta1, vel1, delta2, lr=lr, momentum=mu)
        v2 = mu * delta["w"] + delta2["w"]
        expected2 = theta1["w"] - lr * (mu * v2 + delta2["w"])
        np.testing.assert_allclose(vel2["w"], v2, atol=1e-12)
        np.testing.assert_allclose(theta2["w"], expected2, atol=1e-12)

    def test_fedavg_identity_and_throughput_weights(self) -> None:
        rng = np.random.default_rng(5)
        theta = {"w": rng.normal(size=(2, 3))}
        local1 = {"w": rng.normal(size=(2, 3))}
        local2 = {"w": rng.normal(size=(2, 3))}
        deltas = [
            {"w": theta["w"] - local1["w"]},
            {"w": theta["w"] - local2["w"]},
        ]
        averaged, info = aggregate_deltas(deltas, throughputs=[3.0, 1.0], scale_by_freshness=False)
        self.assertAlmostEqual(info["weights"][0], 0.75)  # type: ignore[index]
        updated, _ = nesterov_update(theta, {}, averaged, lr=1.0, momentum=0.0)
        expected = 0.75 * local1["w"] + 0.25 * local2["w"]
        np.testing.assert_allclose(updated["w"], expected, atol=1e-12)

    def test_async_staleness_shrinks_a_lone_update(self) -> None:
        delta = {"w": np.ones((2, 2))}
        fresh, info_fresh = aggregate_deltas([delta], [1.0], [0], staleness_coef=1.0, scale_by_freshness=True)
        np.testing.assert_allclose(fresh["w"], delta["w"])
        self.assertAlmostEqual(float(info_fresh["freshness_scale"]), 1.0)  # type: ignore[arg-type]
        stale, info_stale = aggregate_deltas([delta], [1.0], [3], staleness_coef=1.0, scale_by_freshness=True)
        np.testing.assert_allclose(stale["w"], delta["w"] / 4.0)
        self.assertAlmostEqual(float(info_stale["freshness_scale"]), 0.25)  # type: ignore[arg-type]


class TestCoordinatorProtocol(unittest.TestCase):
    def test_sync_quorum_is_throughput_weighted_fedavg(self) -> None:
        coord = Coordinator(mode="sync", quorum=2, outer_lr=1.0, outer_momentum=0.0)
        url, stop = serve_in_thread(coord)
        try:
            client = CoordinatorClient(url)
            rng = np.random.default_rng(6)
            theta = {
                "net.lora_A.weight": rng.normal(size=(4, 16)).astype(np.float32),
                "net.lora_B.weight": rng.normal(size=(8, 4)).astype(np.float32),
            }
            client.init_weights(theta)
            local1 = {key: rng.normal(size=value.shape).astype(np.float32) for key, value in theta.items()}
            local2 = {key: rng.normal(size=value.shape).astype(np.float32) for key, value in theta.items()}
            d1 = {key: theta[key] - local1[key] for key in theta}
            d2 = {key: theta[key] - local2[key] for key in theta}
            first = client.submit_delta(
                d1,
                worker_id="t4",
                backend="cuda",
                runtime="torch-cpu",
                base_step=0,
                local_steps=5,
                local_loss=1.0,
                throughput=3.0,
                throughput_unit="examples",
            )
            self.assertFalse(first["applied"])
            self.assertEqual(client.status()["outer_step"], 0)
            second = client.submit_delta(
                d2,
                worker_id="mac",
                backend="mlx",
                runtime="numpy-sim",
                base_step=0,
                local_steps=5,
                local_loss=1.0,
                throughput=1.0,
                throughput_unit="examples",
            )
            self.assertTrue(second["applied"])
            self.assertEqual(second["outer_step"], 1)
            got, step, _ = client.pull_weights()
            self.assertEqual(step, 1)
            for key in theta:
                expected = (3.0 * local1[key] + 1.0 * local2[key]) / 4.0
                self.assertLess(float(np.max(np.abs(got[key] - expected))), 1e-5)
            raw, raw_step, _ = client.pull_weights_npz()
            self.assertEqual(raw_step, 1)
            self.assertLess(max_abs_diff(raw, got), 1e-6)
        finally:
            stop()

    def test_async_does_not_wait_and_shrinks_stale_delta(self) -> None:
        coord = Coordinator(mode="async", quorum=2, outer_lr=1.0, outer_momentum=0.0, staleness_coef=1.0)
        url, stop = serve_in_thread(coord)
        try:
            client = CoordinatorClient(url)
            theta = {"net.lora_A.weight": np.zeros((1, 1), dtype=np.float32), "net.lora_B.weight": np.zeros((1, 1), dtype=np.float32)}
            client.init_weights(theta)
            ones = {key: np.ones((1, 1), dtype=np.float32) for key in theta}
            first = client.submit_delta(
                ones,
                worker_id="t4",
                backend="cuda",
                runtime="torch-cuda",
                base_step=0,
                local_steps=5,
                local_loss=0.5,
                throughput=10.0,
                throughput_unit="tokens",
            )
            self.assertTrue(first["applied"])
            self.assertEqual(first["outer_step"], 1)
            # Stale Mac: still reporting a delta against step 0 after the T4 moved.
            second = client.submit_delta(
                ones,
                worker_id="air",
                backend="mlx",
                runtime="metal",
                base_step=0,
                local_steps=5,
                local_loss=0.8,
                throughput=2.0,
                throughput_unit="tokens",
            )
            self.assertTrue(second["applied"])
            self.assertEqual(second["staleness"], 1)
            got, step, _ = client.pull_weights()
            self.assertEqual(step, 2)
            # First step (fresh, μ=0, η=1): θ = 0 - Δ = -1
            # Second step staleness 1, λ=1: applied Δ = 1/2, θ = -1 - 0.5 = -1.5
            for key in theta:
                self.assertLess(abs(float(got[key].reshape(-1)[0]) - (-1.5)), 1e-5)
            status = client.status()
            backends = {worker["worker_id"]: worker["backend"] for worker in status["workers"]}
            self.assertEqual(backends, {"t4": "cuda", "air": "mlx"})
        finally:
            stop()


class TestHeterogeneousEndToEnd(unittest.TestCase):
    def test_three_outer_rounds_loss_decreases(self) -> None:
        # μ=0, η=1 is the FedAvg special case of the same Nesterov code path:
        # the global LoRA becomes the throughput-weighted average of the two
        # local LoRAs. Same data, fixed throughput, so the average is uniform
        # and the validation loss has to fall. Nonzero momentum is locked in
        # TestOuterOptimizer.
        coord = Coordinator(mode="sync", quorum=2, outer_lr=1.0, outer_momentum=0.0)
        url, stop = serve_in_thread(coord)
        try:
            task = build_task()
            client = CoordinatorClient(url)
            client.init_weights(task["init"])  # type: ignore[arg-type]
            common = [
                "--coordinator",
                url,
                "--outer-rounds",
                "3",
                "--inner-steps",
                "5",
                "--lr",
                "0.08",
                "--weight-decay",
                "0",
                "--fixed-throughput",
                "1",
                "--wait-timeout",
                "30",
            ]
            pt_args = pt_parser().parse_args(common + ["--worker-id", "kaggle-t4", "--device", "cpu"])
            mlx_args = mlx_parser().parse_args(common + ["--worker-id", "macbook", "--force-numpy"])
            errors: list[BaseException] = []
            reports: dict[str, dict] = {}

            def launch(name: str, fn, args) -> None:  # type: ignore[no-untyped-def]
                try:
                    reports[name] = fn(args)
                except BaseException as exc:  # noqa: BLE001 - re-raised after join
                    errors.append(exc)

            threads = [
                threading.Thread(target=launch, args=("pt", run_pt, pt_args)),
                threading.Thread(target=launch, args=("mlx", run_mlx, mlx_args)),
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=60)
            self.assertFalse(any(thread.is_alive() for thread in threads), "worker thread hung")
            if errors:
                raise errors[0]

            self.assertEqual(coord.step, 3)
            self.assertEqual(reports["pt"]["pulled_steps"], [0, 1, 2])
            self.assertEqual(reports["mlx"]["pulled_steps"], [0, 1, 2])
            self.assertEqual(reports["pt"]["pulled_hashes"], reports["mlx"]["pulled_hashes"])
            self.assertEqual(reports["pt"]["backend"], "cpu")
            self.assertEqual(reports["mlx"]["backend"], "mlx")
            self.assertEqual(reports["mlx"]["runtime"], "numpy-sim")

            losses = [validation_mse(snapshot, task) for snapshot in coord.snapshots]
            self.assertEqual(len(losses), 4)
            for index in range(3):
                self.assertLess(losses[index + 1], losses[index], msg=f"val losses {losses}")

            status = client.status()
            by_id = {worker["worker_id"]: worker for worker in status["workers"]}
            self.assertEqual(by_id["kaggle-t4"]["backend"], "cpu")
            self.assertEqual(by_id["macbook"]["backend"], "mlx")
            self.assertGreater(status["elapsed_sec"], 0.0)
            self.assertEqual(status["history"][-1]["outer_step"], 3)
            self.assertEqual(status["history"][-1]["n_contributors"], 2)
        finally:
            stop()


if __name__ == "__main__":
    unittest.main()
