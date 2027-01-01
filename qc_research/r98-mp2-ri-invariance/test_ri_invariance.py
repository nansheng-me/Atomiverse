"""CPU pair fits under orthogonal changes of auxiliary basis."""

import unittest

import numpy as np
import pin
from scipy.linalg import cholesky, solve_triangular


def fitted_pairs(metric, *blocks, cutoff=None):
    """Factor J once and return its retained rank and one Gram per pair block."""
    if cutoff is None:
        lower = cholesky(metric, lower=True)
        rank = lower.shape[0]
        factors = (solve_triangular(lower, block.T, lower=True) for block in blocks)
    else:
        values, vectors = np.linalg.eigh(metric)
        keep = values > cutoff
        whitening = (vectors[:, keep] / np.sqrt(values[keep])).T
        rank = whitening.shape[0]
        factors = (whitening @ block.T for block in blocks)
    return rank, tuple(b.T @ b for b in factors)


def rotation(size):
    """Right multiply by overlapping Givens rotations in increasing axis order."""
    q = np.eye(size)
    for i in range(size - 1):
        q[:, i : i + 2] = q[:, i : i + 2] @ [[0.6, -0.8], [0.8, 0.6]]
    return q


class TestRIInvariance(unittest.TestCase):
    def assert_matrix(self, actual, expected, atol):
        np.testing.assert_equal(actual.shape, expected.shape)
        np.testing.assert_equal(np.isfinite(actual).all(), True)
        np.testing.assert_equal(np.isfinite(expected).all(), True)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, equal_nan=False)

    def bases(self, metric, pairs):
        identity = np.eye(len(metric))
        for name, q in (("original", identity), ("rotated", rotation(len(metric)))):
            self.assert_matrix(q.T @ q, identity, 1e-14)
            transformed = q.T @ metric @ q
            self.assert_matrix(transformed, transformed.T, 1e-14)
            if name == "rotated":
                np.testing.assert_array_less(1e-6, np.max(np.abs(transformed - metric)))
            symmetric = np.tril(transformed) + np.tril(transformed, -1).T
            yield name, symmetric, pairs @ q

    def test_packed_and_occupied_virtual(self):
        metric, pairs, packed, ov = pin.full_fit()
        np.testing.assert_equal(metric.shape, (15, 15))
        np.testing.assert_equal(pairs.shape, (15, 15))
        np.testing.assert_equal(packed.shape, (15, 15))
        np.testing.assert_equal(ov.shape, (6, 6))
        rows = [a * (a + 1) // 2 + i for i in range(2) for a in range(2, 5)]
        np.testing.assert_equal(rows, pin.OV_ROWS)
        for name, j, c in self.bases(metric, pairs):
            svd_rank, dense = pin.dense_fit(j, c)
            np.testing.assert_equal(svd_rank, 15)
            dense_ov = dense[np.ix_(rows, rows)]
            self.assert_matrix(dense, packed, pin.FULL_ATOL)
            self.assert_matrix(dense_ov, ov, pin.FULL_ATOL)
            for cutoff in (None, pin.CUTOFF):
                with self.subTest(basis=name, cutoff=cutoff):
                    rank, (full, selected) = fitted_pairs(j, c, c[rows], cutoff=cutoff)
                    np.testing.assert_equal(rank, 15)
                    for full_ref, selected_ref in ((packed, ov), (dense, dense_ov)):
                        self.assert_matrix(full, full_ref, pin.FULL_ATOL)
                        self.assert_matrix(selected, selected_ref, pin.FULL_ATOL)
                    np.testing.assert_equal(np.linalg.matrix_rank(selected), 6)

    def test_hydrogen_truncated_metric(self):
        metric, pairs, retained, anchor = pin.hydrogen()
        np.testing.assert_equal(metric.shape, (4, 4))
        np.testing.assert_equal(pairs.shape, (3, 4))
        np.testing.assert_equal(retained, 2)
        # PySCF 2.15.1, pin.py h2.gram, using symmetry of the two H sites.
        a, b, c, d = 0.7683408396025457, 0.44343527126193116, 0.569983315120409, 0.29385233630464924
        self.assert_matrix(anchor, np.array([[a, b, c], [b, d, b], [c, b, a]]), pin.H2_ATOL)
        for name, j, block in self.bases(metric, pairs):
            with self.subTest(basis=name):
                svd_rank, dense = pin.dense_fit(j, block)
                np.testing.assert_equal(svd_rank, 2)
                self.assert_matrix(dense, anchor, pin.H2_ATOL)
                rank, (gram,) = fitted_pairs(j, block, cutoff=pin.CUTOFF)
                np.testing.assert_equal(rank, 2)
                for reference in (anchor, dense):
                    self.assert_matrix(gram, reference, pin.H2_ATOL)

    def test_strict_cutoff(self):
        cutoff = 0.25
        above = np.nextafter(cutoff, np.inf)
        metric = np.diag([16.0, cutoff, above, 0.0])
        expected = np.diag([1 / 16, 0.0, 1 / above, 0.0])
        pairs = np.eye(4)
        svd_rank, dense = pin.dense_fit(metric, pairs, cutoff)
        np.testing.assert_equal(svd_rank, 2)
        self.assert_matrix(dense, expected, 1e-14)
        rank, (gram,) = fitted_pairs(metric, pairs, cutoff=cutoff)
        np.testing.assert_equal(rank, 2)
        self.assert_matrix(gram, expected, 1e-14)

    def test_unmatched_rotation_fails(self):
        metric, pairs, packed, _ = pin.full_fit()
        rank, (wrong,) = fitted_pairs(metric, pairs @ rotation(len(metric)))
        np.testing.assert_equal(rank, 15)
        np.testing.assert_equal(wrong.shape, packed.shape)
        np.testing.assert_equal(np.isfinite(wrong).all(), True)
        np.testing.assert_array_less(1e-6, np.max(np.abs(wrong - packed)))
        with np.testing.assert_raises(AssertionError):
            self.assert_matrix(wrong, packed, pin.FULL_ATOL)

    def test_full_solve_keeps_discarded_mode(self):
        delta = 2**-30
        metric = np.array([[1, 1 - delta], [1 - delta, 1]])
        pairs = np.array([[1 + np.sqrt(delta), 1 - np.sqrt(delta)]])
        expected = np.array([[2 / (2 - delta)]])
        rank, (gram,) = fitted_pairs(metric, pairs, cutoff=pin.CUTOFF)
        np.testing.assert_equal(rank, 1)
        self.assert_matrix(gram, expected, 1e-12)
        full_rank, (wrong,) = fitted_pairs(metric, pairs)
        np.testing.assert_equal(full_rank, 2)
        self.assert_matrix(wrong, expected + 2, 1e-6)
        np.testing.assert_array_less(1, abs(wrong[0, 0] - expected[0, 0]))
        with np.testing.assert_raises(AssertionError):
            self.assert_matrix(wrong, expected, 1e-12)
