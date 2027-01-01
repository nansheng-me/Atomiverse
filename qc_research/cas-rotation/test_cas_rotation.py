"""Independent PySCF water pins and analytic tests of the two-electron sector."""

import json
import unittest
from functools import partial
from pathlib import Path

import numpy as np
from cas_rotation import _hamiltonian, solve
from numpy.testing import assert_array_equal, assert_raises

assert_close = partial(np.testing.assert_allclose, rtol=0, equal_nan=False)
ENERGY_ATOL = 1e-10
MATRIX_ATOL = 1e-11


class TestWaterRotation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = json.loads(Path(__file__).with_name("oracle.json").read_text())
        cls.cases = pin["cases"]
        cls.u = np.array([case["u"] for case in cls.cases])
        cls.result = solve(pin["h"], pin["g"], pin["enuc"], pin["ncore"], cls.u)

    def test_active_integrals(self):
        assert_array_equal(self.u[0], np.eye(2))
        assert_array_equal(self.u[1:, :, 0], [[3 / 5, 4 / 5], [12 / 13, -5 / 13]])
        for name in ("f", "g"):
            expected = [case[name] for case in self.cases]
            assert_close(getattr(self.result, name), expected, atol=MATRIX_ATOL)
        changes = np.max(np.abs(self.result.f[1:] - self.result.f[0]), axis=(1, 2))
        np.testing.assert_array_less(1e-6, changes)

    def test_product_basis(self):
        h = self.result.hamiltonian
        assert_close(h, h.swapaxes(1, 2), atol=MATRIX_ATOL)
        for u, rotated in zip(self.u, h, strict=True):
            w = np.kron(u, u)
            assert_close(rotated, w.T @ h[0] @ w, atol=MATRIX_ATOL)

    def test_frozen_core_invariance(self):
        for name in ("core", "active", "total"):
            expected = np.array([case[name] for case in self.cases])
            actual = getattr(self.result, name)
            assert_close(actual, expected, atol=ENERGY_ATOL)
            for energies in (expected, np.atleast_1d(actual)):
                assert_close(energies, energies[0], atol=1e-11)

    def test_reject_unrotated_repulsion(self):
        r = self.result
        wrong = _hamiltonian(r.f[1:], r.g[:1])
        total = r.core + np.linalg.eigvalsh(wrong)[:, 0]
        expected = [case["total"] for case in self.cases[1:]]
        np.asarray_chkfinite(total)
        np.testing.assert_array_less(1e-6, np.abs(total - expected))
        with assert_raises(AssertionError):
            assert_close(total, expected, atol=ENERGY_ATOL)

    def test_reject_missing_core_despite_invariance(self):
        wrong = self.result.active
        expected = [case["total"] for case in self.cases]
        assert_close(wrong, wrong[0], atol=1e-11)
        with assert_raises(AssertionError):
            assert_close(wrong, expected, atol=ENERGY_ATOL)


class TestSolve(unittest.TestCase):
    def test_no_core_noninteracting(self):
        # Both spins occupy the lowest orbital. Reflection is also orthogonal.
        h = np.diag([-2.0, -1.0, 0.5])
        r = solve(h, np.zeros((3,) * 4), 0.25, 0, [np.eye(3)[::-1]])
        assert_close(r.total, [-3.75], atol=ENERGY_ATOL)

    def test_batched_single_orbital_repulsion(self):
        # Both spins in orbital 0 give -2 + 1/2 Ha. The other levels are -1 and 0.
        h = np.diag([-1.0, 0.0, 0.0, 0.0])
        g = np.zeros((4,) * 4)
        g[0, 0, 0, 0] = 0.5
        u, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(32, 4, 4)))
        r = solve(h, g, 0.0, 0, u)
        # Repulsion projects onto the rotated doubly occupied product state.
        pair = np.array([np.kron(row, row) for row in u[:, 0]])
        expected = 0.5 * pair[:, :, None] * pair[:, None, :]
        assert_close(r.g.reshape(expected.shape), expected, atol=MATRIX_ATOL)
        assert_close(r.total, -1.5, atol=ENERGY_ATOL)

    def test_invalid_inputs(self):
        h, g, u = np.eye(3), np.zeros((3,) * 4), np.eye(2)[None]
        args = {"h": h, "g": g, "enuc": 0.0, "ncore": 1, "rotations": u}
        for name, invalid in {
            "h": (h[:2], h.astype(complex), h + np.nan, np.triu(h + 1)),
            "g": (g[:, :, :, :2], g + np.inf, g.astype(complex)),
            "enuc": ([0], np.inf, 1j),
            "ncore": (-1, 3, 1.5, True),
            "rotations": (u[0], u[:0], u[:, :1], u + np.nan, u.astype(complex), u * (1 + 1e-12)),
        }.items():
            for value in invalid:
                with self.subTest(name=name, value=value), assert_raises(ValueError):
                    solve(**(args | {name: value}))
