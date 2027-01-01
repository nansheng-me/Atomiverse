"""Analytic bright-block pins and complete-spectrum tests for the CPU response."""

import unittest
import warnings

import numpy as np
from numpy.testing import assert_, assert_allclose, assert_raises
from pin import DIPOLES, pole_moments, residues, singlet
from resolvent import Resolvent, moments
from scipy.integrate import IntegrationWarning, quad

WIDTHS = (0.02, 0.08, 0.25)
# Characteristic polynomial of the symmetric pair-sum block (see README).
EXACT = np.array([7 / 4, 13 / 8, 399 / 256, 1571 / 1024, 25235 / 16384])
AREAS = np.array([7 / 4, 13 / 12])
DARK = [0, 2]


def assert_dark(weights):
    assert_(weights[DARK].sum() < 1e-24)


def assert_sums(lines):
    assert_allclose(lines.sum(axis=1), AREAS, atol=1e-13, rtol=0)


def integrate(response, width):
    """Integrate both spectral densities over the real line and retain error estimates."""

    def density(omega, channel):
        return -response(omega + 1j * width)[channel].imag / np.pi

    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        return np.array(
            [
                quad(density, -np.inf, np.inf, args=(channel,), epsabs=1e-11, epsrel=1e-11, limit=300)
                for channel in range(2)
            ]
        ).T


class TestSumRule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = singlet()
        cls.h = model["h_singlet"]
        cls.poles = model["singlet"]
        cls.vectors = model["singlet_vectors"]
        cls.lines = residues(cls.poles, cls.vectors, DIPOLES)
        cls.response = Resolvent(cls.h, DIPOLES)

    def test_dark_pair_differences(self):
        dark = np.array([[1, -1, 0, 0], [0, 0, 1, -1]]) / np.sqrt(2)
        assert_allclose(dark @ self.h, np.array([[1 / 2], [7 / 8]]) * dark, atol=1e-13, rtol=0)
        assert_allclose(dark @ DIPOLES, 0, atol=1e-13, rtol=0)
        split = np.sqrt(2) / 8
        assert_allclose(self.poles, [1 / 2, 7 / 8 - split, 7 / 8, 7 / 8 + split], atol=1e-13, rtol=0)
        assert_dark(self.lines[0])
        assert_sums(self.lines)

    def test_complex_pole_sums(self):
        for width in WIDTHS:
            for omega in np.r_[self.poles, -1, 0, 0.8, 2]:
                with self.subTest(width=width, omega=omega):
                    z = omega + 1j * width
                    values = self.response(z)
                    assert_(np.isfinite(values).all())
                    assert_allclose(values, self.lines @ (1 / (z - self.poles)), atol=2e-12, rtol=0)
                    assert_((-values.imag / np.pi >= -2e-12).all())

    def test_contour_moments(self):
        dense = pole_moments(self.poles, self.lines[0])
        assert_allclose(dense, EXACT, atol=5e-13, rtol=0)
        for nodes in (64, 128):
            with self.subTest(nodes=nodes):
                values = moments(self.response, radius=2, nodes=nodes)
                assert_allclose(values, EXACT, atol=5e-13, rtol=0)
                assert_allclose(values, dense, atol=5e-13, rtol=0)

    def test_broadening_preserves_areas(self):
        areas, errors = np.stack([integrate(self.response, width) for width in WIDTHS], axis=1)
        assert_((errors < 5e-11).all())
        assert_allclose(areas, np.broadcast_to(AREAS, areas.shape), atol=1e-10, rtol=0)
        assert_allclose(np.ptp(areas, axis=0), 0, atol=1e-10, rtol=0)

    def test_one_row_sign_flip_breaks_darkness_and_strength(self):
        changed = DIPOLES.copy()
        changed[1] *= -1
        lines = residues(self.poles, self.vectors, changed)
        weights, strengths = lines
        assert_allclose(weights[DARK], [1, 0], atol=1e-13, rtol=0)
        assert_allclose(strengths.sum(), 5 / 6, atol=1e-13, rtol=0)
        assert_raises(AssertionError, assert_dark, weights)
        assert_raises(AssertionError, assert_sums, lines)
        mutated = moments(Resolvent(self.h, changed), radius=2, nodes=64)
        assert_allclose(mutated[:2], [EXACT[0], 5 / 4], atol=5e-13, rtol=0)
