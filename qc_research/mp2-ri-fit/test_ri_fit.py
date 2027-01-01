"""Regression against full-rank analytic ERIs and the independently unpacked MP2 block."""

import unittest

import numpy as np
from pin import ATOL_HA, CONTROL_MIN_HA, OV_ROWS, SUPERDIAGONAL, reference
from ri_fit import reconstruct


class TestReconstruct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packed, cls.ov = reference()
        n = len(cls.packed)
        s = np.eye(n) + SUPERDIAGONAL * np.eye(n, k=1)
        cls.c = cls.packed @ s
        cls.metric = s.T @ cls.c

    def test_full_rank_pairs(self):
        actual = reconstruct(self.c, self.metric)
        assert actual.shape == (15, 15)
        assert actual.dtype == np.float64
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, actual.T, atol=ATOL_HA, rtol=0, equal_nan=False)
        np.testing.assert_allclose(actual, self.packed, atol=ATOL_HA, rtol=0, equal_nan=False)

    def test_occupied_virtual_rows(self):
        actual = reconstruct(self.c[OV_ROWS], self.metric)
        assert actual.shape == (6, 6)
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, actual.T, atol=ATOL_HA, rtol=0, equal_nan=False)
        np.testing.assert_allclose(actual, self.ov, atol=ATOL_HA, rtol=0, equal_nan=False)

    def test_identity_metric_fails_reference(self):
        wrong = reconstruct(self.c, np.eye(len(self.metric)))
        assert wrong.shape == self.packed.shape
        assert np.isfinite(wrong).all()
        assert np.max(np.abs(wrong - self.packed)) > CONTROL_MIN_HA
        with np.testing.assert_raises(AssertionError):
            np.testing.assert_allclose(wrong, self.packed, atol=ATOL_HA, rtol=0, equal_nan=False)

    def test_one_auxiliary_function(self):
        actual = reconstruct([[2], [-1]], [[4]])
        assert actual.dtype == np.float64
        np.testing.assert_array_equal(actual, [[1, -0.5], [-0.5, 0.25]])

    def test_invalid_shapes(self):
        for c, j in (
            (np.ones(2), np.eye(2)),
            (np.empty((0, 2)), np.eye(2)),
            (np.empty((2, 0)), np.empty((0, 0))),
            (np.eye(2), np.ones(2)),
            (np.eye(2), np.ones((2, 3))),
            (np.eye(2), np.eye(3)),
        ):
            with self.subTest(c=c.shape, j=j.shape), np.testing.assert_raises(ValueError):
                reconstruct(c, j)

    def test_invalid_values(self):
        for value in (1j, np.inf, -np.inf, np.nan):
            with self.subTest(value=value, argument="C"), np.testing.assert_raises(ValueError):
                reconstruct([[value]], [[1]])
            with self.subTest(value=value, argument="J"), np.testing.assert_raises(ValueError):
                reconstruct([[1]], [[value]])

    def test_asymmetric_metric(self):
        # The lower triangle alone would pass Cholesky.
        with np.testing.assert_raises(ValueError):
            reconstruct([[1, 2]], [[1, 0.5], [0, 1]])

    def test_asymmetry_lost_in_float64(self):
        n = 2**53
        metric = np.array([[2 * n, n], [n + 1, 2 * n]], dtype=np.int64)
        with np.testing.assert_raises_regex(ValueError, "symmetric"):
            reconstruct([[2**27, 0]], metric)

    def test_nonpositive_metric(self):
        for metric in ([[1, 1], [1, 1]], [[1, 2], [2, 1]]):
            with self.subTest(metric=metric), np.testing.assert_raises(np.linalg.LinAlgError):
                reconstruct([[1, 2]], metric)
