"""Check whether the converged selected root is the global ground state."""

import unittest

import numpy as np
from pin import DENSE_ATOL, EPSILON, NELEC, SELECTED_ATOL, T, U, analytic_ground, dense_reference, integrals
from pyscf.fci import selected_ci


def selected_root(h, eri):
    """Run one adaptive CPU root and embed its coefficients in the full determinant basis."""
    solver = selected_ci.SelectedCI()
    solver.select_cutoff = solver.ci_coeff_cutoff = 0.0
    # Davidson drops directions by squared norm, so keep them down to the residual target.
    energy, ci = solver.kernel(
        h, eri, len(h), NELEC, nroots=1, tol=1e-12, tol_residual=SELECTED_ATOL, lindep=SELECTED_ATOL**2
    )
    if not solver.converged:
        raise RuntimeError("Selected CI failed to converge")
    full = selected_ci.to_fci(ci, len(h), NELEC).ravel()
    return energy, ci.shape, full


class TestCasSeed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h, cls.eri = integrals()
        cls.matrix, cls.ground, _ = dense_reference(cls.h, cls.eri)

    def test_seed_has_unique_lowest_diagonal(self):
        diagonal = self.matrix.diagonal()
        np.testing.assert_equal(diagonal[0], 2 * EPSILON)
        np.testing.assert_array_less(diagonal[0], diagonal[1:])

    def test_disconnected_root_fails_ground_energy_check(self):
        energy, shape, full = selected_root(self.h, self.eri)
        np.testing.assert_equal(shape, (1, 1))
        np.testing.assert_allclose([np.linalg.norm(full), abs(full[0]) ** 2], 1.0, rtol=0, atol=DENSE_ATOL)
        residual = np.linalg.norm(self.matrix @ full - energy * full)
        gap = energy - self.ground
        np.testing.assert_allclose(
            [energy, residual, gap],
            [2 * EPSILON, 0.0, 2 * EPSILON - analytic_ground()],
            rtol=0,
            atol=SELECTED_ATOL,
            equal_nan=False,
        )
        np.testing.assert_array_less(1.0, gap)
        # Only the ground-energy comparison may fail. The solver and residual checks must pass.
        with np.testing.assert_raises(AssertionError):
            np.testing.assert_allclose(energy, self.ground, rtol=0, atol=SELECTED_ATOL)

    def test_dimer_first_recovers_ground_energy(self):
        order = [1, 2, 0]
        h = self.h[np.ix_(order, order)]
        eri = self.eri[np.ix_(order, order, order, order)]
        matrix, ground, _ = dense_reference(h, eri)
        np.testing.assert_allclose(ground, self.ground, rtol=0, atol=DENSE_ATOL)

        energy, shape, full = selected_root(h, eri)
        np.testing.assert_equal(shape, (2, 2))
        np.testing.assert_allclose(np.linalg.norm(full), 1.0, rtol=0, atol=DENSE_ATOL)
        np.testing.assert_allclose(np.linalg.norm(matrix @ full - energy * full), 0.0, rtol=0, atol=SELECTED_ATOL)
        np.testing.assert_allclose(energy, self.ground, rtol=0, atol=SELECTED_ATOL)

    def test_selected_residual_on_open_chain(self):
        # A larger connected sector exercises Davidson stopping before the space is exhausted.
        chain = np.arange(5)
        h = np.zeros((6, 6))
        h[-1, -1] = EPSILON
        h[chain[:-1], chain[1:]] = h[chain[1:], chain[:-1]] = -T
        eri = np.zeros(h.shape * 2)
        eri[chain, chain, chain, chain] = U

        energy, shape, full = selected_root(h, eri)
        np.testing.assert_equal(shape, (5, 5))
        coeff = full.reshape(h.shape)
        residual = h @ coeff + coeff @ h - energy * coeff
        residual[chain, chain] += U * coeff[chain, chain]
        np.testing.assert_allclose(np.linalg.norm(residual), 0.0, rtol=0, atol=SELECTED_ATOL)
