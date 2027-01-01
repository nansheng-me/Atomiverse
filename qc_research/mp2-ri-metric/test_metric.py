"""CPU regression against frozen integrals and analytic metric tests."""

import json
import unittest
from pathlib import Path

import numpy as np
from metric import fitted_pairs


class TestFittedPairs(unittest.TestCase):
    def test_h2_packed_pairs(self):
        # pin.py checks the forced eigen route against a separate dense SVD.
        ref = json.loads(Path(__file__).with_name("reference.json").read_text())
        factor = fitted_pairs(ref["metric"], ref["pairs"], ref["cutoff"])
        assert factor.shape == (ref["rank"], len(ref["gram"]))
        assert np.isfinite(factor).all()
        np.testing.assert_allclose(factor.T @ factor, ref["gram"], atol=1e-11, rtol=0, equal_nan=False)

    def test_strict_absolute_cutoff(self):
        cutoff = 0.25
        above = np.nextafter(cutoff, np.inf)
        metric = np.diag([16.0, cutoff, above, 0.0])
        factor = fitted_pairs(metric, np.eye(4), cutoff)
        assert factor.shape == (2, 4)
        expected = np.diag([1 / 16, 0, 1 / above, 0])
        np.testing.assert_allclose(factor.T @ factor, expected, atol=1e-14, rtol=0, equal_nan=False)

    def test_rank_one_gram_survives_eigenvalue_overflow(self):
        # The sum mode has eigenvalue 2a and squared pair projection 2a.
        for a in (1.0, 1e308):
            with self.subTest(a=a):
                factor = fitted_pairs(np.full((2, 2), a), np.full((2, 1), np.sqrt(a)), a)
                assert factor.shape == (1, 1)
                np.testing.assert_allclose(factor.T @ factor, 1, atol=1e-14, rtol=0, equal_nan=False)

    def test_overflow_does_not_hide_a_negative_mode(self):
        # An infinite upper eigenvalue would also make the roundoff allowance infinite.
        with np.testing.assert_raises(ValueError):
            fitted_pairs([[1e308, 1.1e308], [1.1e308, 1e308]], np.eye(2), 1)

    def test_roundoff_does_not_set_a_second_cutoff(self):
        eps = np.finfo(float).eps
        factor = fitted_pairs(np.diag([-eps, eps, 1]), [[1], [np.sqrt(eps)], [2]], 0)
        assert factor.shape == (2, 1)
        np.testing.assert_allclose(factor.T @ factor, 5, atol=1e-14, rtol=0, equal_nan=False)

    def test_empty_retained_space(self):
        with np.errstate(divide="raise", invalid="raise"):
            factor = fitted_pairs(np.zeros((2, 2)), np.ones((2, 3)), 0)
        assert factor.shape == (0, 3)
        np.testing.assert_array_equal(factor.T @ factor, np.zeros((3, 3)))

    def test_full_solve_keeps_spurious_difference_mode(self):
        delta = 2**-30
        metric = np.array([[1, 1 - delta], [1 - delta, 1]])
        pairs = np.array([[1 + np.sqrt(delta)], [1 - np.sqrt(delta)]])
        # The normalized sum mode has squared projection 2 and eigenvalue 2 - delta.
        expected = 2 / (2 - delta)
        factor = fitted_pairs(metric, pairs, 1e-7)
        assert factor.shape == (1, 1)
        np.testing.assert_allclose(factor.T @ factor, expected, atol=1e-12, rtol=0, equal_nan=False)

        # A full solve adds 2 * delta / delta from the difference mode.
        untruncated = pairs.T @ np.linalg.solve(metric, pairs)
        error = abs(untruncated.item() - expected)
        assert np.isfinite(error) and error > 1
        with np.testing.assert_raises(AssertionError):
            np.testing.assert_allclose(untruncated, expected, atol=1e-12, rtol=0, equal_nan=False)

    def test_invalid_inputs(self):
        identity = np.eye(2)
        for metric in (np.ones((2, 3)), [[1, 2], [0, 1]], np.diag([1, -0.01]), np.diag([1, np.inf]), 1j * identity):
            with self.subTest(metric=metric), np.testing.assert_raises(ValueError):
                fitted_pairs(metric, identity, 1)
        for pairs in (np.ones(2), np.ones((3, 2)), np.diag([1, np.nan]), 1j * identity):
            with self.subTest(pairs=pairs), np.testing.assert_raises(ValueError):
                fitted_pairs(identity, pairs, 0)
        for cutoff in (-1, np.inf, np.nan, 1j, [0]):
            with self.subTest(cutoff=cutoff), np.testing.assert_raises(ValueError):
                fitted_pairs(identity, identity, cutoff)
