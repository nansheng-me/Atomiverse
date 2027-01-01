"""Polarization-resolved oscillator strengths of a complete TDA singlet manifold."""

import unittest
from functools import partial

import numpy as np
from fixtures.bse.bse import solve
from pin import ATOL, DELTA, DIPOLES, DIRECTIONS, EPS, G, reference

assert_close = partial(np.testing.assert_allclose, atol=ATOL, rtol=0, equal_nan=False)


def oscillator_strengths(energy, vectors, dipoles, directions):
    """Return dimensionless sums and per-root weights for nonzero linear directions (rows).

    Use a common excitation energy in Ha, orthonormal singlet columns and
    matching spatial transition dipole rows in bohr.
    """
    axes = np.asarray(directions, dtype=float).T
    # Keep the largest component at unit magnitude before squaring.
    axes = axes / np.max(np.abs(axes), axis=0)
    axes /= np.linalg.norm(axes, axis=0)
    amplitudes = (vectors.conj().T @ dipoles) @ axes
    weights = 4 * energy * np.abs(amplitudes) ** 2
    return weights.sum(axis=0), weights


class TestOscillator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pair = np.zeros((4, 4))
        pair[0, 1:] = pair[1:, 0] = np.asarray(G) / 10
        result = solve(EPS, np.multiply.outer(pair, pair), 1)
        energies = result["singlet"]
        vectors = result["singlet_vectors"]
        gap = float(DELTA)
        assert_close(energies, [gap, gap, gap + 2 * np.dot(G, G) / 100])
        assert_close(result["h_singlet"] @ vectors - vectors * energies, 0)
        assert_close(vectors.conj().T @ vectors, np.eye(3))

        cls.energy = energies[:2].mean()
        cls.doublet = vectors[:, :2]
        cls.dipoles = np.asarray([DIPOLES], dtype=float)[result["i"], result["a"] - 1]
        cls.expected = np.array([float(reference(p)) for p in DIRECTIONS])
        cls.sums, cls.weights = oscillator_strengths(cls.energy, cls.doublet, cls.dipoles, DIRECTIONS)

    def test_directional_sums(self):
        assert_close(self.sums, self.expected)
        assert_close(self.sums[-1], 0)
        mu = np.sqrt(2) * self.dipoles.T @ self.doublet
        assert_close(self.sums[:3].mean(), (2 / 3) * self.energy * np.linalg.norm(mu) ** 2)

    def test_direction_rescaling(self):
        scaled = np.asarray(DIRECTIONS, dtype=float)
        scaled[::2] *= 2e-162
        scaled[1::2] *= -1.5e308
        sums, weights = oscillator_strengths(self.energy, self.doublet, self.dipoles, scaled)
        assert_close(sums, self.expected)
        assert_close(weights, self.weights)

    def test_unitary_invariance(self):
        rotations = {
            "45 degrees": np.array([[1, -1], [1, 1]]) / np.sqrt(2),
            "interchange": np.array([[0, 1], [1, 0]]),
            "complex": np.array([[1, 1j], [1j, 1]]) / np.sqrt(2),
        }
        largest_change = 0.0
        for name, rotation in rotations.items():
            with self.subTest(rotation=name):
                assert_close(rotation.conj().T @ rotation, np.eye(2))
                rotated = self.doublet @ rotation
                sums, weights = oscillator_strengths(self.energy, rotated, self.dipoles, DIRECTIONS)
                assert_close(sums, self.expected)
                assert_close(sums, self.sums)
                largest_change = max(largest_change, np.max(np.abs(weights - self.weights)))
        assert largest_change > 1e-6

    def test_swapped_axes_fail_directional_check(self):
        swapped = self.dipoles[:, [1, 0, 2]]
        sums, _ = oscillator_strengths(self.energy, self.doublet, swapped, DIRECTIONS)
        assert_close(sums[:3].mean(), self.expected[:3].mean())
        assert abs(sums[0] - self.expected[0]) > 1e-3
        with np.testing.assert_raises(AssertionError):
            assert_close(sums, self.expected)
