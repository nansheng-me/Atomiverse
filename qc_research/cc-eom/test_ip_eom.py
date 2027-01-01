"""IP-EOM normalization regression against exact spectral projectors."""

import unittest
from unittest.mock import patch

import numpy as np
from ip_eom import solve
from pin import reference

ATOL_HA = 1e-12
ATOL = 1e-12


def check_equations(matrix, energies, left, right):
    for residual in (matrix @ right - right * energies, matrix.T @ left - left * energies):
        np.testing.assert_allclose(np.linalg.norm(residual, axis=0), 0, atol=ATOL_HA, rtol=0, equal_nan=False)


def check_overlap(left, right):
    np.testing.assert_allclose(left.T @ right, np.eye(right.shape[1]), atol=ATOL, rtol=0, equal_nan=False)


class TestIpEom(unittest.TestCase):
    def test_exact_projectors(self):
        exact = reference()
        matrix, roots, projectors = (np.asarray(x, dtype=float) for x in exact)
        for jacobian in (matrix, np.asarray(exact[0], dtype=object)):
            with self.subTest(dtype=jacobian.dtype):
                energies, left, right = solve(jacobian)
                np.testing.assert_allclose(energies, roots, atol=ATOL_HA, rtol=0, equal_nan=False)
                check_equations(matrix, energies, left, right)
                np.testing.assert_allclose(np.linalg.norm(right, axis=0), 1, atol=ATOL, rtol=0, equal_nan=False)
                check_overlap(left, right)
                products = np.einsum("ij,kj->jik", right, left)
                np.testing.assert_allclose(products, projectors, atol=ATOL, rtol=0, equal_nan=False)

    def test_doubled_left_column_preserves_equations_but_breaks_overlap(self):
        matrix = np.asarray(reference()[0], dtype=float)
        energies, left, right = solve(matrix)
        check_overlap(left, right)
        changed = left.copy()
        changed[:, 0] *= 2
        check_equations(matrix, energies, changed, right)
        np.testing.assert_allclose(changed.T @ right, np.diag([2, 1]), atol=ATOL, rtol=0, equal_nan=False)
        with np.testing.assert_raises(AssertionError):
            check_overlap(changed, right)

    def test_signed_overlap_and_shared_sort(self):
        # Supply valid pairs in descending order with the first left vector reversed.
        matrix = np.diag([2.0, 1.0])
        pairs = (np.diag(matrix), np.diag([-1.0, 1.0]), np.eye(2))
        with patch("ip_eom.eig", return_value=pairs):
            energies, left, right = solve(matrix)
        np.testing.assert_allclose(energies, [1, 2], atol=ATOL_HA, rtol=0, equal_nan=False)
        check_equations(matrix, energies, left, right)
        check_overlap(left, right)

    def test_rejects_unsupported_jacobians(self):
        z = np.complex128(1j)
        mixed = np.array([[2, z], [-z, 3]], dtype=object)
        for matrix in ([], np.empty((0, 0)), [[1, 2]], [[1j]], mixed, [[np.nan]], [[np.inf]]):
            with self.subTest(matrix=matrix), np.testing.assert_raises(ValueError):
                solve(matrix)

    def test_rejects_complex_repeated_or_unstable_roots(self):
        with np.testing.assert_raises_regex(ValueError, "real"):
            solve([[0, -1], [1, 0]])
        with np.testing.assert_raises_regex(ValueError, "distinct"):
            solve(np.eye(2))
        with np.testing.assert_raises_regex(ValueError, "overlap"):
            solve([[1, 1], [0, 1 + 1e-9]])
