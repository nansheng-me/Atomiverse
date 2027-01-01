"""Check a complete three-root singlet cluster and its guard."""

import sys
import unittest
from functools import cache

import numpy as np
import pin

sys.path.insert(0, str(pin.FIXTURES))
try:
    from iterative import lowest, operator, screen
finally:
    sys.path.pop(0)


@cache
def problem(n, delta):
    """Share one screened operator per case, independent of the dense reference."""
    eps, factor = pin.model(n, delta)
    eri = np.multiply.outer(factor, factor)
    op = operator(eps, 1, eri, screen(eps, 1, eri), "singlet")
    return pin.reference(eps, factor), op


def _residual_norms(action, vectors, energies):
    return np.linalg.norm(action @ vectors - vectors * energies, axis=0)


def _projector_error(ref, vectors):
    cluster = vectors[:, :3]
    return np.linalg.norm(cluster @ cluster.T - ref.projector)


def check_cluster(ref, energies, vectors, residuals):
    """Validate four sorted eigenpairs and the column residuals from the backend action."""
    np.testing.assert_equal(energies.shape, (4,))
    np.testing.assert_equal(vectors.shape, (len(ref.h), 4))
    np.testing.assert_equal(residuals.shape, (4,))
    for array in (energies, vectors, residuals):
        if not (np.isrealobj(array) and np.isfinite(array).all()):
            raise AssertionError("Expected real, finite results")
    if np.any(np.diff(energies) < 0):
        raise AssertionError("Unsorted Ritz values")
    np.testing.assert_allclose(energies, ref.energies, atol=pin.RITZ_ATOL, rtol=0)
    gram_error = np.linalg.norm(vectors.T @ vectors - np.eye(4))
    np.testing.assert_allclose(gram_error, 0, atol=pin.GRAM_ATOL, rtol=0, err_msg="Gram error")
    dense_residuals = _residual_norms(ref.h, vectors, energies)
    np.testing.assert_allclose(dense_residuals, 0, atol=pin.RITZ_ATOL, rtol=0, err_msg="Dense residuals (Ha)")
    if not ((residuals >= 0) & (residuals <= pin.RITZ_ATOL)).all():
        raise AssertionError(f"Operator residuals (Ha) {residuals}")
    error = _projector_error(ref, vectors)
    np.testing.assert_allclose(error, 0, atol=pin.PROJECTOR_ATOL, rtol=0, err_msg="Projector error")


class TestKrylov(unittest.TestCase):
    def test_cluster(self):
        for case in (pin.EXACT, pin.SPLIT):
            with self.subTest(case=case):
                ref, op = problem(*case)
                check_cluster(ref, *lowest(op, 4))

    def test_rotation_within_exact_cluster(self):
        ref, op = problem(*pin.EXACT)
        vectors = ref.vectors.copy()
        vectors[:, :3] = vectors[:, :3] @ (2 / 3 - np.eye(3))
        residuals = _residual_norms(op, vectors, ref.energies)
        check_cluster(ref, ref.energies, vectors, residuals)

    def test_guard_mixing_fails_only_projector(self):
        ref, op = problem(*pin.EXACT)
        angle = 2e-9
        cosine, sine = np.cos(angle), np.sin(angle)
        vectors = ref.vectors.copy()
        vectors[:, [0, 3]] = vectors[:, [0, 3]] @ [[cosine, -sine], [sine, cosine]]
        error = _projector_error(ref, vectors)
        np.testing.assert_allclose(error, np.sqrt(2) * abs(sine), atol=1e-15, rtol=0)
        residuals = _residual_norms(op, vectors, ref.energies)
        with np.testing.assert_raises_regex(AssertionError, "Projector error"):
            check_cluster(ref, ref.energies, vectors, residuals)

    def test_split_swap_preserves_projector_but_fails_residual(self):
        ref, op = problem(*pin.SPLIT)
        vectors = ref.vectors[:, [2, 1, 0, 3]]
        error = _projector_error(ref, vectors)
        np.testing.assert_allclose(error, 0, atol=pin.PROJECTOR_ATOL, rtol=0, err_msg="Projector error")
        residuals = _residual_norms(op, vectors, ref.energies)
        np.testing.assert_array_less(pin.RITZ_ATOL, residuals.max())
        with np.testing.assert_raises_regex(AssertionError, "Dense residuals"):
            check_cluster(ref, ref.energies, vectors, residuals)
