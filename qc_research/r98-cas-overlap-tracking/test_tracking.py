"""Offline unit checks and avoided-crossing regression against an independent process."""

import json
import subprocess
import sys
import unittest
from functools import partial
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_raises_regex
from tracking import solve, track

ATOL = 1e-12
close = partial(assert_allclose, atol=ATOL, rtol=0, equal_nan=False)


def scrambled(e, c):
    # Move the spectator as well as the pair, including on the initial frame.
    order = (np.arange(len(e))[:, None] + [2, 1, 0]) % 3
    signs = (-1.0) ** (np.arange(len(e))[:, None] + [1, 0, 1])
    return np.take_along_axis(e, order, axis=1), np.take_along_axis(c, order[:, None, :], axis=2) * signs[:, None, :]


class TestTracking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = Path(__file__).with_name("pin.py")
        cls.ref = json.loads(subprocess.check_output([sys.executable, "-B", str(pin)]))

    def test_avoided_crossing(self):
        cases = (
            ("fine", [-2, -1, -0.25, 0, 0.25, 1, 2], [0, 1, 2]),
            ("crossing_start", [0, -1, 0, 1], [0, 1, 2]),
            ("coarse", [-2, 2], [1, 0, 2]),
            ("rank_change", [19, 21], [0, 2, 1]),
        )
        for name, grid, final_ranks in cases:
            case = self.ref[name]
            assert_array_equal(case["grid"], grid)
            assert case["g"] == 0.05
            frames = case["frames"]
            e, c = solve(grid, case["g"])
            for energies, vectors in ((e, c), scrambled(e, c)):
                roots = track(energies, vectors)
                assert_array_equal(roots.indices, [f["indices"] for f in frames])
                close(roots.energies, [f["energies"] for f in frames])
                close(roots.vectors.mT, [f["vectors"] for f in frames])
                close(roots.vectors.mT @ roots.vectors, np.broadcast_to(np.eye(3), c.shape))
                close(roots.overlaps, [f["overlaps"] for f in frames[1:]])
                signed = np.sum(roots.vectors[:-1] * roots.vectors[1:], axis=1)
                close(signed, roots.overlaps)
                assert np.all(signed > 0)
                assert all(f["margin"] > ATOL for f in frames[1:])
            assert_array_equal(roots.indices[-1], final_ranks)
            if name in ("fine", "crossing_start"):
                assert_array_equal(roots.indices, np.tile([0, 1, 2], (len(grid), 1)))
                close(np.min(e[:, 1] - e[:, 0]), 0.1)
            else:
                energy_only = np.trace(np.square(frames[-1]["signed_matrix"]))
                assert np.sum(roots.overlaps[-1] ** 2) > energy_only + ATOL

    def test_initial_sign_at_crossing(self):
        # At x = 0 the lower state is (u - v) / sqrt(2). Its two equal
        # magnitudes can round to adjacent floats in the analytic formula.
        frames = self.ref["crossing_start"]["frames"]
        expected = np.array([1, -1, 0]) / np.sqrt(2)
        close(frames[0]["vectors"][0], expected)
        e, c = solve([0], 0.05)
        c[0, :, 0] = expected
        c[0, 1, 0] = np.nextafter(c[0, 1, 0], -np.inf)
        close(track(e, c).vectors[0, :, 0], expected)
        # A second step makes the second component the unique anchor.
        c[0, 1, 0] = np.nextafter(c[0, 1, 0], -np.inf)
        close(track(e, c).vectors[0, :, 0], -expected)

    def test_resolved_small_gap(self):
        # Scaling the coupled block by a positive constant leaves its CI
        # vectors and overlaps unchanged while both levels stay below 1 Ha.
        case = self.ref["fine"]
        frames = case["frames"]
        e, c = solve(case["grid"], 1e-6)
        close(np.min(e[:, 1] - e[:, 0]), 2e-6)
        roots = track(e, c)
        assert_array_equal(roots.indices, [f["indices"] for f in frames])
        close(roots.vectors.mT, [f["vectors"] for f in frames])
        close(roots.overlaps, [f["overlaps"] for f in frames[1:]])

    def test_global_assignment_beats_greedy(self):
        # Orthogonal columns. The greedy first choice scores (22² + 27² + 18²)/31².
        # The optimum scores (21² + 27² + 21²)/31², with two sign corrections.
        rotation = np.array([[22, -21, -6], [6, 14, -27], [21, 18, 14]]) / 31
        roots = track(np.tile([-1, 0, 1], (2, 1)), [np.eye(3), rotation])
        assert_array_equal(roots.indices[1], [1, 2, 0])
        close(roots.overlaps[0], np.array([21, 27, 21]) / 31)

    def test_carry_swap_and_correct_a_sign_flip(self):
        frames = self.ref["coarse"]["frames"]
        e, c = solve([-2, 2, 2], 0.05)
        c[2, :, 1] *= -1
        assert c[1, :, 1] @ c[2, :, 1] < 0
        roots = track(e, c)
        assert_array_equal(roots.indices[2], frames[-1]["indices"])
        close(roots.vectors[2].T, frames[-1]["vectors"])
        close(roots.overlaps[1], 1.0)

    def test_pair_invariant_under_internal_rotation(self):
        case = self.ref["pair"]
        assert_array_equal(case["grid"], self.ref["fine"]["grid"])
        assert case["g"] == 1e-7 and self.ref["gap"] == 1e-6
        e, c = solve(case["grid"], case["g"])
        angles = np.linspace(-1.3, 1.7, len(e))
        a, b = np.cos(angles), np.sin(angles)
        rotated = c.copy()
        rotated[:, :, :2] = c[:, :, :2] @ np.array([[a, -b], [b, a]]).transpose(2, 0, 1)
        for energies, vectors in ((e, c), scrambled(e, rotated)):
            block = track(energies, vectors)
            close(np.sort(block.spectrum, axis=1), case["spectrum"])
            p = block.projectors
            close(np.linalg.norm(p - case["projectors"], axis=(1, 2)), 0)
            close(p, p.mT)
            close(p @ p, p)
            assert np.all(np.linalg.matrix_rank(p) == 2)
            close(block.traces, case["traces"])
            close(np.trace(p[:-1] @ p[1:], axis1=1, axis2=2), block.traces)
            spectator = block.spectator
            assert np.all(spectator.indices == 2)
            close(spectator.energies, 1.0)
            close(spectator.vectors[:, :, 0], case["spectators"])
            close(p @ spectator.vectors, 0)
            close(spectator.overlaps[:, 0], np.sqrt(np.array(case["traces"]) - 1))

    def test_wide_pair_spectator_signs(self):
        case = self.ref["wide_pair"]
        assert_array_equal(case["grid"], [10, -10, 10])
        assert case["g"] == 1e-8
        block = track(*solve(case["grid"], case["g"]))
        normals = np.array(case["spectators"])
        close(normals[0], np.array([5, 0, -4]) / np.sqrt(41))
        close(np.sum(normals[:-1] * normals[1:], axis=1), 9 / 41)
        close(block.spectator.vectors[:, :, 0], normals)
        close(block.traces, case["traces"])
        close(np.linalg.norm(block.projectors - case["projectors"], axis=(1, 2)), 0)

    def test_upper_pair_across_unit_energy(self):
        case = self.ref["upper_pair"]
        assert_array_equal(case["grid"], [19.97498, 19.97499, -19.97499])
        assert case["g"] == 0.05
        r = case["g"] * np.hypot(1, case["grid"])
        close(case["spectrum"], [[r[0], 1], [1, r[1]], [1, r[2]]])
        block = track(*scrambled(*solve(case["grid"], case["g"])))
        close(block.spectrum, case["spectrum"])
        assert np.all(block.spectator.indices == 0)
        close(block.spectator.energies[:, 0], -r)
        close(block.spectator.vectors[:, :, 0], case["spectators"])
        close(np.linalg.norm(block.projectors - case["projectors"], axis=(1, 2)), 0)
        close(block.traces, case["traces"])

    def test_nonorthonormal_columns_rejected(self):
        for invalid in (np.diag([2, 1, 1]), np.diag([1, 1, 1 + 1e-9]), np.eye(3)[:, [0, 0, 2]]):
            with self.subTest(columns=invalid), assert_raises_regex(ValueError, "orthonormal"):
                track([[0, 0, 1], [0, 0, 1]], [np.eye(3), invalid])

    def test_spectator_contamination_changes_projector(self):
        case = self.ref["pair"]
        e, c = solve(case["grid"], case["g"])
        c[1] = c[1] @ np.array([[0.8, 0, -0.6], [0, 1, 0], [0.6, 0, 0.8]])
        error = np.linalg.norm(track(e, c).projectors[1] - case["projectors"][1])
        assert error > ATOL
        close(error, np.sqrt(2) * 0.6)

    def test_zero_spectator_overlap_rejected(self):
        e = np.tile([0, 1e-7, 1], (2, 1))
        with assert_raises_regex(ValueError, "Zero overlap"):
            track(e, [np.eye(3), np.eye(3)[:, ::-1]])
        # (1, 0, 2) and (-2, 0, 1) are orthogonal before diagonalization.
        for g in (1e-10, 8.4e-9):
            with self.subTest(g=g), assert_raises_regex(ValueError, "Zero overlap"):
                track(*solve([-4, 16], g))

    def test_resolved_small_spectator_overlap(self):
        x = 16 + 1e-11
        spectator = track(*solve([-4, x], 1e-10)).spectator
        assert 0 < spectator.overlaps[0, 0] < ATOL
        close(spectator.vectors[1, :, 0], np.array([x, 0, -8]) / np.hypot(x, 8))

    def test_changing_cluster_rejected(self):
        e, c = solve([0, 2], 3e-7)
        with assert_raises_regex(ValueError, "persistent pair"):
            track(e, c)
