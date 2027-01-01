"""Analytic uniform response and independent finite-momentum dense pins."""

import unittest

import numpy as np
from ladder import SpinFlipLadder

_ATOL = 1e-12


class TestSpinFlipLadder(unittest.TestCase):
    def assert_spectrum(self, spectrum, expected_energies, expected_weights):
        energies, weights = spectrum
        assert energies.shape == (len(expected_energies),)
        assert weights.shape == energies.shape
        assert np.isfinite(energies).all()
        assert np.isfinite(weights).all()
        assert (np.diff(energies) > 0).all()
        assert (weights >= 0).all()
        np.testing.assert_allclose(weights.sum(), 0.5, atol=_ATOL, rtol=0)
        np.testing.assert_allclose(energies, expected_energies, atol=_ATOL, rtol=0)
        np.testing.assert_allclose(weights, expected_weights, atol=_ATOL, rtol=0)

    def test_uniform_goldstone_and_vertex_mismatch(self):
        # At q=0 only the uniform state has weight, with E = 2 - J/2 eV.
        ladder = SpinFlipLadder(0)
        matched = ladder.solve(4.0)
        shifted = ladder.solve(3.0)
        self.assert_spectrum(matched, [0.0], [0.5])
        self.assert_spectrum(shifted, [0.5], [0.5])
        with np.testing.assert_raises(AssertionError):
            self.assert_spectrum(shifted, [0.0], [0.5])

    def test_weak_coupling_uniform_sum_rule(self):
        ladder = SpinFlipLadder(0)
        for vertex in (2.0**-32, 2.0**-42):
            with self.subTest(vertex=vertex):
                self.assert_spectrum(ladder.solve(vertex), [2 - vertex / 2], [0.5])

    def test_uniform_pole_for_numpy_scalars(self):
        ladder = SpinFlipLadder(0)
        for vertex in (np.float32(3.1), np.int8(12)):
            with self.subTest(vertex=vertex):
                self.assert_spectrum(ladder.solve(vertex), [2 - float(vertex) / 2], [0.5])

    def test_finite_momentum_dense_poles_and_weights(self):
        # pin.py, third record, q = π/3 and J = 4 eV (NumPy 2.6.0 eigh).
        self.assert_spectrum(
            SpinFlipLadder(1).solve(4.0),
            [0.11591980630758793, 1.9861076328247538, 2.397972560867659],
            [0.4870057221109905, 0.010392235850068215, 0.0026020420389411517],
        )

    def test_invalid_vertex(self):
        ladder = SpinFlipLadder(0)
        for vertex in (0.0, -1.0, np.inf, np.nan, np.complex64(3 + 2j)):
            with self.subTest(vertex=vertex), np.testing.assert_raises(ValueError):
                ladder.solve(vertex)
