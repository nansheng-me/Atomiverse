"""Polarized oscillator strengths of a finite Γ singlet TDA doublet."""

import unittest
from itertools import product

import numpy as np
from fixtures.bse.bse import solve
from numpy.testing import assert_allclose, assert_array_equal
from pin import DIPOLES_4, DIRECTIONS, ENERGIES_16, OMEGA, reference

ROOT_ATOL = 1e-13
STRENGTH_ATOL = 1e-12


def weights(energy, amplitudes, unit_directions):
    """Return root-by-direction strengths for projected dipoles C†D in bohr."""
    return 4 * energy * np.abs(amplitudes @ unit_directions.T) ** 2


class TestBrightDark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        eps = np.array(ENERGIES_16) / 16
        identity = np.eye(len(eps))
        eri = np.einsum("pq,rs->pqrs", identity, identity) / 16
        cls.result = solve(eps, eri, 2)
        labels = list(zip(cls.result["i"], cls.result["a"], strict=True))
        assert_array_equal(labels, list(product(range(2), range(2, len(eps)))))
        cls.dipoles = np.array(DIPOLES_4) / 4
        assert_array_equal(cls.dipoles.shape, (len(labels), 3))
        directions = np.array(DIRECTIONS)
        cls.unit = directions / np.linalg.norm(directions, axis=1, keepdims=True)

        energies = cls.result["singlet"]
        cls.selected = np.abs(energies - float(OMEGA)) <= ROOT_ATOL
        assert_array_equal(np.count_nonzero(cls.selected), 2)
        cls.roots = cls.result["singlet_vectors"][:, cls.selected]
        cls.energy = energies[cls.selected].mean()
        cls.amplitudes = cls.roots.conj().T @ cls.dipoles
        cls.active, exact = reference()
        cls.expected = np.array(exact, dtype=float)
        cls.isotropic = float(sum(exact[:3]) / 3)

    def test_analytic_pin(self):
        assert_array_equal(self.active, [0, 4])
        assert_array_equal(self.expected, [1, 1 / 4, 1 / 4, 9 / 8, 0])
        assert_array_equal(self.isotropic, 1 / 2)

    def test_isolated_doublet(self):
        energies = self.result["singlet"]
        vectors = self.result["singlet_vectors"]
        h = self.result["h_singlet"]
        diagonal = np.array([8, 10, 15, 6, 8, 13]) / 16
        assert_allclose(h, np.diag(diagonal), rtol=0, atol=ROOT_ATOL)
        assert_allclose(energies, np.sort(diagonal), rtol=0, atol=ROOT_ATOL)
        spectators = energies[~self.selected]
        gaps = [
            self.energy - spectators[spectators < self.energy].max(),
            spectators[spectators > self.energy].min() - self.energy,
        ]
        assert_allclose(gaps, [1 / 8, 1 / 8], rtol=0, atol=ROOT_ATOL)
        assert_allclose(h @ vectors - vectors * energies, 0, rtol=0, atol=ROOT_ATOL)
        assert_allclose(vectors.conj().T @ vectors, np.eye(6), rtol=0, atol=ROOT_ATOL)
        projector = self.roots @ self.roots.conj().T
        assert_allclose(projector, np.diag([1, 0, 0, 0, 1, 0]), rtol=0, atol=ROOT_ATOL)

    def assert_strengths(self, parts):
        totals = parts.sum(axis=0)
        assert_allclose(totals, self.expected, rtol=0, atol=STRENGTH_ATOL)
        assert_allclose(totals[:3].mean(), self.isotropic, rtol=0, atol=STRENGTH_ATOL)

    def test_basis_invariance(self):
        self.assert_strengths(weights(self.energy, self.amplitudes, self.unit))
        # Resolve the equal-dipole pair without assuming an eigensolver gauge.
        bright_dark = np.eye(6)[:, self.active] @ np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        transform = self.roots.conj().T @ bright_dark
        assert_allclose(transform.conj().T @ transform, np.eye(2), rtol=0, atol=ROOT_ATOL)
        assert_allclose(self.roots @ transform, bright_dark, rtol=0, atol=ROOT_ATOL)
        amplitudes = transform.conj().T @ self.amplitudes
        for name, rotation, x_weights in (
            ("bright/dark", np.eye(2), [1, 0]),
            ("real", np.array([[3, -4], [4, 3]]) / 5, [0.36, 0.64]),
            ("complex", np.array([[1, 1j], [1j, 1]]) / np.sqrt(2), [0.5, 0.5]),
        ):
            with self.subTest(basis=name):
                adjoint = rotation.conj().T
                assert_allclose(adjoint @ rotation, np.eye(2), rtol=0, atol=ROOT_ATOL)
                rotated = adjoint @ amplitudes
                assert_allclose(rotated, (bright_dark @ rotation).conj().T @ self.dipoles, rtol=0, atol=ROOT_ATOL)
                parts = weights(self.energy, rotated, self.unit)
                assert_allclose(parts[:, 0], x_weights, rtol=0, atol=STRENGTH_ATOL)
                self.assert_strengths(parts)

    def test_occupied_fastest_dipoles_fail(self):
        wrong = self.dipoles[[0, 3, 1, 4, 2, 5]]
        parts = weights(self.energy, self.roots.conj().T @ wrong, self.unit)
        assert_allclose(parts[:, 0].sum(), 0.5, rtol=0, atol=STRENGTH_ATOL)
        np.testing.assert_raises(AssertionError, self.assert_strengths, parts)
