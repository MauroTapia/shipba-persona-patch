"""Tests for the rank-1 bake, the breakpoint, and the patch file.

Run from the repo root or from this directory:

    python3 -m unittest discover -s spikes/option-a-gdb-patcher -v
    python3 spikes/option-a-gdb-patcher/test_spike.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

SPIKE_DIR = Path(__file__).resolve().parent
if str(SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(SPIKE_DIR))

from gdb_hook import BreakpointHit, ResidualBreakpointHook
from math_patch import (
    apply_patch_artifact,
    apply_random_control,
    apply_rank1_reflection,
    compute_direction,
    load_patch_artifact,
    save_patch_artifact,
)
from run_spike import run_synthetic


def _unit(vector: torch.Tensor) -> torch.Tensor:
    return vector / torch.linalg.vector_norm(vector)


class TestRank1Math(unittest.TestCase):
    def setUp(self) -> None:
        self.dtype = torch.float64
        generator = torch.Generator().manual_seed(7)
        self.weight = torch.randn(8, 5, dtype=self.dtype, generator=generator)
        self.v = _unit(torch.randn(8, dtype=self.dtype, generator=generator))

    def test_orthogonal_projection_zeroes_v_component(self) -> None:
        edited = apply_rank1_reflection(self.weight, self.v, alpha=1.0)
        self.assertEqual(edited.shape, self.weight.shape)
        self.assertEqual(edited.dtype, self.weight.dtype)
        # v^T W' == 0
        self.assertTrue(torch.allclose(self.v @ edited, torch.zeros(5, dtype=self.dtype), atol=1e-10))
        # The input weight is not mutated.
        self.assertFalse(torch.allclose(edited, self.weight))

    def test_householder_flips_v_and_preserves_orthogonal_norms(self) -> None:
        edited = apply_rank1_reflection(self.weight, self.v, alpha=2.0)
        # v^T W' == - v^T W
        self.assertTrue(torch.allclose(self.v @ edited, -(self.v @ self.weight), atol=1e-10))

        eye = torch.eye(self.v.numel(), dtype=self.dtype)
        projector = eye - torch.outer(self.v, self.v)
        # Directions orthogonal to v are unchanged, so their norm is too.
        self.assertTrue(torch.allclose(projector @ edited, projector @ self.weight, atol=1e-10))
        orth_before = torch.linalg.matrix_norm(projector @ self.weight, ord="fro")
        orth_after = torch.linalg.matrix_norm(projector @ edited, ord="fro")
        self.assertTrue(torch.allclose(orth_after, orth_before, atol=1e-10))

        orthogonal = torch.randn(self.v.numel(), dtype=self.dtype)
        orthogonal = orthogonal - torch.dot(orthogonal, self.v) * self.v
        orthogonal = _unit(orthogonal)
        self.assertTrue(torch.allclose(orthogonal @ edited, orthogonal @ self.weight, atol=1e-10))

        # Householder is an isometry: the whole matrix keeps its Frobenius norm.
        self.assertTrue(
            torch.allclose(
                torch.linalg.matrix_norm(edited, ord="fro"),
                torch.linalg.matrix_norm(self.weight, ord="fro"),
                atol=1e-10,
            )
        )

    def test_square_matrix_defaults_to_left_down_proj_side(self) -> None:
        weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=self.dtype)
        direction = torch.tensor([1.0, 0.0], dtype=self.dtype)
        edited = apply_rank1_reflection(weight, direction, alpha=1.0)
        expected = torch.tensor([[0.0, 0.0], [3.0, 4.0]], dtype=self.dtype)
        self.assertTrue(torch.allclose(edited, expected, atol=1e-12))

    def test_right_projection_matches_input_side(self) -> None:
        direction = _unit(torch.randn(5, dtype=self.dtype))
        projected = apply_rank1_reflection(self.weight, direction, alpha=1.0)
        reflected = apply_rank1_reflection(self.weight, direction, alpha=2.0)
        self.assertTrue(
            torch.allclose(projected @ direction, torch.zeros(8, dtype=self.dtype), atol=1e-10)
        )
        self.assertTrue(torch.allclose(reflected @ direction, -(self.weight @ direction), atol=1e-10))

    def test_random_control_matches_frobenius_and_is_orthogonal(self) -> None:
        patched = apply_rank1_reflection(self.weight, self.v, alpha=2.0)
        randomised = apply_random_control(self.weight, self.v, alpha=2.0, seed=42)
        delta_patch = patched - self.weight
        delta_random = randomised - self.weight
        norm_patch = torch.linalg.matrix_norm(delta_patch, ord="fro")
        norm_random = torch.linalg.matrix_norm(delta_random, ord="fro")
        self.assertTrue(torch.allclose(norm_random, norm_patch, rtol=0.0, atol=1e-10))

        singular = torch.linalg.svd(delta_random, full_matrices=False)
        direction = singular.U[:, 0]
        self.assertLess(abs(float(torch.dot(direction, self.v))), 1e-8)
        self.assertLess(float(singular.S[1]), 1e-8 * float(singular.S[0]))

        again = apply_random_control(self.weight, self.v, alpha=2.0, seed=42)
        self.assertTrue(torch.allclose(again, randomised, atol=1e-12))

    def test_compute_direction_is_unit_and_cancels_shared_axis(self) -> None:
        pos = torch.tensor([[2.0, 0.5], [2.0, 0.5]], dtype=self.dtype)
        neg = torch.tensor([[0.0, 0.5], [0.0, 0.5]], dtype=self.dtype)
        direction = compute_direction(pos, neg)
        self.assertTrue(torch.allclose(direction, torch.tensor([1.0, 0.0], dtype=self.dtype)))
        self.assertAlmostEqual(float(torch.linalg.vector_norm(direction)), 1.0, places=12)


class _Drift(torch.nn.Module):
    """Emits ``(step * slope) * v`` so the firing token is arithmetic, not luck."""

    def __init__(self, direction: torch.Tensor, slope: float = 0.25) -> None:
        super().__init__()
        self.direction = direction
        self.slope = slope
        self.step = 0

    def forward(self, _ignored: torch.Tensor) -> torch.Tensor:
        hidden = (self.step * self.slope) * self.direction
        self.step += 1
        return hidden


class TestBreakpoint(unittest.TestCase):
    def test_hook_fires_at_expected_token_when_activation_drifts(self) -> None:
        direction = torch.zeros(4)
        direction[0] = 1.0
        module = _Drift(direction, slope=0.25)
        hook = ResidualBreakpointHook(
            direction, threshold=0.5, k=3, layer_name="drift", raise_on_hit=True
        )
        hook.register(module)
        dummy = torch.zeros(1)
        # proj = 0, 0.25, 0.50, 0.75, 1.00. Three hits at/above 0.5 land on step 4.
        with self.assertRaises(BreakpointHit) as caught:
            for _ in range(10):
                module(dummy)
        self.assertEqual(caught.exception.step, 4)
        self.assertEqual(len(caught.exception.history), 5)
        self.assertAlmostEqual(caught.exception.projection, 1.0, places=6)
        self.assertEqual(caught.exception.layer, "drift")
        hook.close()

        # The streak is not complete one token earlier.
        early = _Drift(direction, slope=0.25)
        quiet = ResidualBreakpointHook(direction, threshold=0.5, k=3, raise_on_hit=True)
        quiet.register(early)
        for _ in range(4):
            early(dummy)
        self.assertFalse(quiet.fired)
        quiet.close()

    def test_streak_resets_when_projection_drops(self) -> None:
        direction = torch.tensor([1.0, 0.0])
        schedule = [0.6, 0.6, 0.0, 0.9, 0.9, 0.9]

        class Scripted(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.index = 0

            def forward(self, _ignored: torch.Tensor) -> torch.Tensor:
                value = schedule[self.index]
                self.index += 1
                return torch.tensor([value, 0.0])

        module = Scripted()
        hook = ResidualBreakpointHook(direction, threshold=0.5, k=3, raise_on_hit=True)
        hook.register(module)
        with self.assertRaises(BreakpointHit) as caught:
            for _ in range(len(schedule)):
                module(torch.zeros(1))
        self.assertEqual(caught.exception.step, 5)
        hook.close()

    def test_moving_average_window(self) -> None:
        direction = torch.tensor([1.0, 0.0])
        # Averages of the last 2, once the window is full: 0.5, 0.5, 0.5.
        schedule = [0.0, 1.0, 0.0, 1.0]

        class Scripted(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.index = 0

            def forward(self, _ignored: torch.Tensor) -> torch.Tensor:
                value = schedule[self.index]
                self.index += 1
                return torch.tensor([value, 0.0])

        module = Scripted()
        hook = ResidualBreakpointHook(
            direction, threshold=0.5, k=3, window=2, raise_on_hit=False
        )
        hook.register(module)
        for _ in range(len(schedule)):
            module(torch.zeros(1))
        self.assertTrue(hook.fired)
        assert hook.hit is not None
        self.assertEqual(hook.hit.step, 3)
        hook.close()

    def test_orthogonal_activation_does_not_fire(self) -> None:
        direction = torch.tensor([1.0, 0.0, 0.0, 0.0])

        class Sideways(torch.nn.Module):
            def forward(self, hidden: torch.Tensor) -> torch.Tensor:
                return hidden

        module = Sideways()
        hook = ResidualBreakpointHook(direction, threshold=0.5, k=1, raise_on_hit=True)
        hook.register(module)
        orthogonal = torch.tensor([0.0, 3.0, 0.0, 0.0])
        for _ in range(6):
            module(orthogonal)
        self.assertFalse(hook.fired)
        self.assertTrue(all(abs(value) < 1e-6 for value in hook.history))
        hook.close()


class TestArtifact(unittest.TestCase):
    def setUp(self) -> None:
        self.dtype = torch.float64
        generator = torch.Generator().manual_seed(11)
        self.weight = torch.randn(6, 4, dtype=self.dtype, generator=generator)
        pos = torch.randn(5, 6, dtype=self.dtype, generator=generator) + 1.5
        neg = torch.randn(5, 6, dtype=self.dtype, generator=generator)
        self.direction = compute_direction(pos, neg)
        self.name = "model.layers.15.mlp.down_proj"

    def _assert_roundtrip(self, suffix: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"patch{suffix}"
            save_patch_artifact(
                path,
                {self.name: self.direction},
                alpha=2.0,
                metadata={"model": "synthetic", "pairs": 32, "side": "left"},
            )
            loaded = load_patch_artifact(path)
            self.assertEqual(loaded.alpha, 2.0)
            self.assertEqual(loaded.metadata["model"], "synthetic")
            self.assertEqual(loaded.metadata["pairs"], 32)
            self.assertTrue(torch.allclose(loaded.directions[self.name], self.direction, atol=1e-12))
            baked = apply_patch_artifact({self.name: self.weight}, loaded)
            direct = apply_rank1_reflection(self.weight, self.direction, alpha=2.0)
            self.assertTrue(torch.allclose(baked[self.name], direct, atol=1e-10))
            # Loading and applying must not change the caller's matrix.
            self.assertFalse(torch.allclose(baked[self.name], self.weight))

    def test_pt_roundtrip_reproduces_weights(self) -> None:
        self._assert_roundtrip(".pt")

    def test_safetensors_roundtrip_reproduces_weights(self) -> None:
        try:
            import safetensors  # noqa: F401
        except ImportError:
            self.skipTest("safetensors is not installed")
        self._assert_roundtrip(".safetensors")


class TestSyntheticDemo(unittest.TestCase):
    def test_four_arms_and_live_breakpoint(self) -> None:
        report = run_synthetic(verbose=False)
        self.assertEqual(report["live_breakpoint_step"], 4)
        self.assertEqual(report["live_answer"], "42")
        self.assertTrue(report["live_math_verify"])
        arms = report["arms"]
        self.assertFalse(arms["base"]["math_verify"])
        self.assertEqual(arms["base"]["tokens"], 12)
        self.assertEqual(arms["base"]["breakpoint"], 4)
        self.assertFalse(arms["harness"]["math_verify"])
        self.assertEqual(arms["harness"]["answer"], "17")
        self.assertLess(arms["harness"]["tokens"], arms["base"]["tokens"])
        self.assertTrue(arms["patch"]["math_verify"])
        self.assertEqual(arms["patch"]["answer"], "42")
        self.assertNotIn("repeat", arms["patch"]["tokens_text"])
        self.assertIsNone(arms["patch"]["breakpoint"])
        self.assertFalse(arms["random"]["math_verify"])
        self.assertEqual(arms["random"]["tokens"], 12)
        self.assertEqual(arms["random"]["breakpoint"], 4)
        self.assertAlmostEqual(report["frobenius_patch"], report["frobenius_random"], places=8)
        self.assertLess(report["random_alignment"], 1e-8)


if __name__ == "__main__":
    unittest.main()
