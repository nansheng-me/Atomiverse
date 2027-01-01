"""Check the Bethe transform against quadrature and spectral sum rules."""

import unittest

import numpy as np
import pin
from bethe import green
from numpy.testing import assert_raises

TOL = 1e-12
COARSE = pin.rule(512)
FINE = pin.rule(1024)


def assert_agreement(z, d, actual, reference):
    error = np.maximum(d, abs(z)) * abs(actual - reference)
    assert np.max(error) <= TOL, f"maximum scaled error {np.max(error)}"


def assert_causal(z, g):
    assert np.all(z.imag * g.imag < 0)


def assert_tail(z, g):
    assert np.max(abs(z * g - 1)) <= TOL


class TestBethe(unittest.TestCase):
    def test_normalization(self):
        for _, masses in (COARSE, FINE):
            assert np.all(masses > 0)
            assert abs(masses.sum() - 1) <= 1e-14

    def test_quadrature_refinement(self):
        for d in pin.HALF_BANDWIDTHS:
            with self.subTest(d=d):
                z = d * pin.GRID
                coarse = pin.quadrature(z, d, *COARSE)
                fine = pin.quadrature(z, d, *FINE)
                assert np.isfinite([coarse, fine]).all()
                assert_agreement(z, d, fine, coarse)

    def test_green_against_quadrature(self):
        for d in pin.HALF_BANDWIDTHS:
            with self.subTest(d=d):
                z = d * pin.GRID
                g = green(z, d)
                assert g.shape == (22,)
                assert g.dtype == np.complex128
                assert np.isfinite(g).all()
                assert_agreement(z, d, g, pin.quadrature(z, d, *FINE))

    def test_causality_and_reflection(self):
        for d in pin.HALF_BANDWIDTHS:
            with self.subTest(d=d):
                z = d * pin.GRID
                g = green(z, d)
                assert_causal(z, g)
                assert_agreement(z, d, green(z.conj(), d), g.conj())

    def test_unit_spectral_weight(self):
        for d in pin.HALF_BANDWIDTHS:
            with self.subTest(d=d):
                z = d * pin.GRID
                tail = z[(z.real == 0) & (abs(z.imag) / d >= 1e8)]
                assert tail.size == 4
                assert_tail(tail, green(tail, d))

    def test_large_finite_arguments(self):
        z = np.array([[1e308j, 1e308 + 1e308j], [-1e308j, -1e308 - 1e308j]])
        with np.errstate(over="raise", invalid="raise"):
            g = green(z, 2)
        assert g.shape == z.shape
        assert_tail(z, g)

    def test_scaling_preserves_half_plane(self):
        d = 3e307
        upper = np.array([5e-324j, -4.5e307 + 5e-324j])
        z = np.array([upper, upper.conj()])
        # Boundary values of D G at Re(z)/D = 0 and -3/2.
        exterior = -3 + np.sqrt(5)
        expected = [[-2j, exterior], [2j, exterior]]
        np.testing.assert_allclose(d * green(z, d), expected, rtol=0, atol=TOL)

    def test_wrong_sheet_fails_both_checks(self):
        d, z = 2.0, -1.2 + 0.1j
        wrong = 2 / (z + np.sqrt(z**2 - d**2))
        reference = pin.quadrature(z, d, *FINE)
        with assert_raises(AssertionError):
            assert_causal(z, wrong)
        with assert_raises(AssertionError):
            assert_agreement(z, d, wrong, reference)

    def test_subtraction_loses_tail(self):
        d, z = 2.0, 2e12j
        wrong = 2 * (z - np.sqrt(z**2 - d**2)) / d**2
        with assert_raises(AssertionError):
            assert_tail(z, wrong)

    def test_invalid_half_bandwidth(self):
        for d in (0, -1, np.inf, np.nan, 1 + 1j, [2.0]):
            with self.subTest(d=d), assert_raises(ValueError):
                green(1j, d)

    def test_invalid_energy(self):
        for z in (0, 3, np.inf * 1j, complex(np.nan, 1), [1j, 1.0]):
            with self.subTest(z=z), assert_raises(ValueError):
                green(z, 2)
