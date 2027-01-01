"""Regression against a projected spectrum and independent failure controls."""

import unittest

import numpy as np
import pin
from fixtures.dmft.dmft import local_matrix
from moments import diagnose
from numpy.testing import assert_allclose, assert_raises_regex


def check_moments(actual, expected):
    for r, tolerance in enumerate(pin.MOMENT_ATOL):
        assert_allclose(actual[r], expected[r], atol=tolerance, rtol=0, equal_nan=False, err_msg=f"M{r}")


def check_causality(result):
    minimum = result.min_eigenvalues.min()
    if not np.isfinite(minimum) or minimum < -pin.ATOL:
        raise AssertionError(f"causality at {result.worst_frequency:g} eV: minimum {minimum:g} eV^-1")


class TestMoments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        z = pin.MU + 1j * pin.OMEGA
        sigma = np.outer(pin.V, pin.V.conj()) / (z[:, None, None] - pin.EPSILON)
        cls.green, _ = local_matrix(z, pin.H, pin.WEIGHTS, sigma)
        cls.exact, cls.spectral, cls.moments = pin.reference()

    def test_local_matrix(self):
        assert_allclose(self.green, self.exact, atol=pin.ATOL, rtol=0, equal_nan=False)
        result = diagnose(pin.OMEGA, self.green)
        check_moments(result.moments, self.moments)
        check_causality(result)
        assert_allclose(result.reflection_error, 0, atol=pin.ATOL, rtol=0, equal_nan=False)
        assert_allclose(result.spectral, self.spectral, atol=pin.ATOL, rtol=0, equal_nan=False)
        expected = np.linalg.eigvalsh(self.spectral)[:, 0]
        assert_allclose(result.min_eigenvalues, expected, atol=pin.ATOL, rtol=0, equal_nan=False)

    def test_missing_pole_weight_fails_only_second_moment(self):
        wrong = self.moments.copy()
        wrong[2] -= np.outer(pin.V, pin.V.conj())
        result = diagnose(pin.OMEGA, self.green)
        check_causality(result)
        with assert_raises_regex(AssertionError, "M2"):
            check_moments(result.moments, wrong)

    def test_indefinite_low_pair_passes_scalar_sign_checks(self):
        g = self.green.copy()
        low = np.flatnonzero(pin.OMEGA > 0)[0]
        partner = np.flatnonzero(-pin.OMEGA[low] == pin.OMEGA)[0]
        real_part = (g[low] + g[low].conj().T) / 2
        g[low] = real_part + 1j * np.array([[-1, 2], [2, -1]])
        g[partner] = g[low].conj().T
        result = diagnose(pin.OMEGA, g)
        assert np.all(g[low].diagonal().imag < 0)
        assert g[low].trace().imag < 0
        assert_allclose(result.min_eigenvalues[[low, partner]], -1, atol=pin.ATOL, rtol=0, equal_nan=False)
        assert abs(result.worst_frequency) == pin.OMEGA[low]
        assert result.reflection_error <= pin.ATOL
        check_moments(result.moments, self.moments)
        with assert_raises_regex(AssertionError, r"causality at -?1 eV: minimum -1 "):
            check_causality(result)

    def test_unpaired_hermitian_shift_breaks_reflection(self):
        g = self.green.copy()
        g[0, 0, 0] += 0.25
        order = np.roll(np.arange(len(g)), 3)
        result = diagnose(pin.OMEGA[order], g[order])
        assert_allclose(result.reflection_error, 0.25, atol=pin.ATOL, rtol=0, equal_nan=False)
        assert_allclose(result.spectral, self.spectral[order], atol=pin.ATOL, rtol=0, equal_nan=False)
        check_moments(result.moments, self.moments)
        check_causality(result)

    def test_unnormalized_single_pole(self):
        # A zero-energy pole with residue 3 has G = 3/(iω) and no higher moments.
        green = (3 / (1j * pin.OMEGA))[:, None, None]
        result = diagnose(pin.OMEGA, green)
        check_moments(result.moments, np.array([3, 0, 0])[:, None, None])
        check_causality(result)

    def test_dense_single_pole(self):
        # Expanding 1/(iω - E) gives M_r = E**r.
        w = np.arange(-511, 512, 2)
        energy = 0.005
        green = (1 / (1j * w - energy))[:, None, None]
        result = diagnose(w, green)
        check_moments(result.moments, np.array([1, energy, energy**2])[:, None, None])
        check_causality(result)

    def test_unresolved_second_moment(self):
        # Even well-separated nodes lose the slope when ω² amplifies roundoff.
        w = pin.OMEGA * 1e4
        green = (1 / (1j * w - 0.005))[:, None, None]
        with assert_raises_regex(ValueError, "M2"):
            diagnose(w, green)

    def test_integer_reference_grid(self):
        w = np.arange(-199, 200, 2, dtype=np.int16)
        margins = np.linalg.eigvalsh(pin.reference(w)[1])[:, 0]
        expected = np.linalg.eigvalsh(pin.reference(w.astype(float))[1])[:, 0]
        np.testing.assert_array_less(0, margins)
        assert_allclose(margins, expected, atol=pin.ATOL, rtol=0, equal_nan=False)

    def test_invalid_samples(self):
        for g in (self.green[:-1], self.green[:, :, :1], self.green[:, :0, :0], self.green[0]):
            with self.subTest(shape=g.shape), assert_raises_regex(ValueError, "square matrix"):
                diagnose(pin.OMEGA, g)
        for value in (np.inf, np.nan):
            g = self.green.copy()
            g[0, 0, 1] = value
            with self.subTest(value=value), assert_raises_regex(ValueError, "infs or NaNs"):
                diagnose(pin.OMEGA, g)

    def test_invalid_grid(self):
        for value in (0, -10, np.inf, np.nan):
            w = pin.OMEGA.copy()
            w[0] = value
            with self.subTest(value=value), assert_raises_regex(ValueError, "pairs|infs or NaNs"):
                diagnose(w, self.green)
        with assert_raises_regex(ValueError, "four"):
            diagnose(pin.OMEGA[4:-4], self.green[4:-4])
        with assert_raises_regex(ValueError, "real frequency"):
            diagnose(1j * pin.OMEGA, self.green)
        with assert_raises_regex(ValueError, "real frequency"):
            pin.reference(1j * pin.OMEGA)

    def test_singular_tail(self):
        for gap, message in ((0, "distinct"), (1e-10, "ill-conditioned")):
            w = pin.OMEGA.copy()
            w[-1] = w[-2] + gap
            w[0] = -w[-1]
            with self.subTest(gap=gap), assert_raises_regex(ValueError, message):
                diagnose(w, self.green)
