"""Signed full-BSE spectra, the TDA limit and a screened singlet regression."""

import json
import unittest
from pathlib import Path

import numpy as np
from bse_full import roots
from fixtures.bse.bse import solve
from numpy.testing import assert_allclose, assert_raises
from pin import dense_roots
from scipy.linalg import eigvalsh

with Path(__file__).with_name("pins.jsonl").open() as stream:
    PINS = {row["case"]: row for row in map(json.loads, stream)}


class TestRoots(unittest.TestCase):
    def test_signed_spectra(self):
        assert set(PINS) == {"scalar", "noncommuting", "repeated"}
        for name, row in PINS.items():
            A, B = np.array(row["A"]), np.array(row["B"])
            n = len(A)
            atol = 1e-13 if name == "scalar" else 1e-11
            assert row["units"] == "Ha" and row["atol"] == atol and row["rtol"] == 0
            for mode, coupling in (("full", B), ("tda", np.zeros_like(B))):
                with self.subTest(case=name, mode=mode):
                    values = roots(A, coupling)
                    assert values.shape == (2 * n,) and np.isfinite(values).all()
                    assert np.all(values[:n] < 0) and np.all(values[n:] > 0)
                    assert np.all(np.diff(values) >= 0)
                    assert_allclose(values[:n], -values[n:][::-1], atol=atol, rtol=0, equal_nan=False)
                    assert_allclose(values, row[mode], atol=atol, rtol=0, equal_nan=False)
                    assert_allclose(values, dense_roots(A, coupling, atol), atol=atol, rtol=0, equal_nan=False)
                    if mode == "tda":
                        assert_allclose(values[n:], eigvalsh(A), atol=atol, rtol=0, equal_nan=False)

    def test_screened_singlet(self):
        # TestBSE.test_scalar uses the rank-one kernel v = F outer F.
        pair = np.array([[0.2, 0.1], [0.1, 0.3]])
        v = np.multiply.outer(pair, pair)
        result = solve([-0.3, 0.2], v, 1)
        i, a = result["i"], result["a"]
        A = result["h_singlet"]
        B = 2 * v[i[:, None], a[:, None], i, a] - result["w"][i[:, None], a, a[:, None], i]
        row = PINS["scalar"]
        assert_allclose(A, row["A"], atol=1e-13, rtol=0, equal_nan=False)
        assert_allclose(B, row["B"], atol=1e-13, rtol=0, equal_nan=False)
        omega = np.sqrt((0.5 - 0.06 / 1.08 + 0.02) ** 2 - (0.02 - 0.01 / 1.08) ** 2)
        full = roots(A, B)
        tda = roots(A, np.zeros_like(B))
        assert_allclose(full, [-omega, omega], atol=1e-13, rtol=0, equal_nan=False)
        assert_allclose(full, row["full"], atol=1e-13, rtol=0, equal_nan=False)
        assert_allclose(tda, row["tda"], atol=1e-13, rtol=0, equal_nan=False)
        assert_allclose(tda[1:], result["singlet"], atol=1e-13, rtol=0, equal_nan=False)

    def test_missing_coupling_fails_full_reference(self):
        row = PINS["noncommuting"]
        tda = roots(row["A"], np.zeros_like(row["B"]))
        assert_allclose(tda, row["tda"], atol=1e-11, rtol=0, equal_nan=False)
        assert np.max(np.abs(tda - row["full"])) > 1e-6
        with assert_raises(AssertionError):
            assert_allclose(tda, row["full"], atol=1e-11, rtol=0, equal_nan=False)

    def test_rejects_unstable_modes(self):
        # Singular and indefinite M, then zero and negative squared roots with M > 0.
        for coupling in (1.0, 1.1, -1.0, -1.1):
            with self.subTest(coupling=coupling), assert_raises(ValueError):
                roots([[1.0]], [[coupling]])

    def test_rejects_nondiagonal_zero_modes(self):
        # The singular block has identical rows and annihilates (1, -1).
        D = np.array([[0.5, -0.5], [-0.5, 0.5]])
        for A, B in ((np.eye(2), D), (0.5 * np.eye(2), -0.5 * D)):
            with self.subTest(B=B), assert_raises(ValueError):
                roots(A, B)

    def test_soft_tda_mode(self):
        # (1, -1, 0) has eigenvalue delta. The other two follow from the
        # trace and determinant on the subspace with equal first two entries.
        delta = 2.0**-27
        A = np.array([[1, 1, 0.25], [1, 1, 0.25], [0.25, 0.25, 1]]) + delta * np.eye(3)
        splitting = np.sqrt(1.5) / 2
        expected = delta + np.array([0.0, 1.5 - splitting, 1.5 + splitting])
        signed = np.concatenate((-expected[::-1], expected))
        assert_allclose(roots(A, np.zeros_like(A)), signed, atol=1e-13, rtol=0, equal_nan=False)

    def test_stability_uses_each_block_scale(self):
        # M = 2**-52 I is well conditioned even though P is nearly 2 I.
        A = np.eye(2)
        B = (1.0 - 2.0**-52) * A
        omega = np.sqrt((1 - B[0, 0]) * (1 + B[0, 0]))
        assert_allclose(roots(A, B), [-omega, -omega, omega, omega], atol=1e-13, rtol=0, equal_nan=False)

    def test_rejects_bad_shapes(self):
        for bad in (np.empty((0, 0)), np.ones(2), np.ones((2, 3)), np.ones((2, 2, 2))):
            with self.subTest(shape=bad.shape), assert_raises(ValueError):
                roots(bad, bad)
        with assert_raises(ValueError):
            roots(np.eye(2), np.eye(3))

    def test_rejects_invalid_entries_in_either_block(self):
        for bad in (
            np.eye(2, dtype=complex),
            np.eye(2, dtype=np.float32),
            np.diag([1.0, np.nan]),
            np.diag([1.0, np.inf]),
            np.array([[0.1, 0.01], [0.01 + 2e-13, 0.1]]),
        ):
            with self.subTest(block=bad):
                with assert_raises(ValueError):
                    roots(bad, np.zeros((2, 2)))
                with assert_raises(ValueError):
                    roots(2 * np.eye(2), bad)
