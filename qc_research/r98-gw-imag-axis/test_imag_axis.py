"""Full complex comparisons for the finite-q imaginary-axis model."""

import json
import unittest

import numpy as np
from imag_axis import ImaginaryAxis
from pin import REFERENCE, TAIL_HA, exact_pin


def check_matrix(actual, expected, atol):
    """Check every complex entry, including the conjugate symmetry of each matrix."""
    np.testing.assert_equal(actual.shape, expected.shape)
    np.testing.assert_equal(np.isfinite(actual).all(), True)
    np.testing.assert_allclose(actual, actual.conj().swapaxes(-1, -2), atol=atol, rtol=0, equal_nan=False)
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, equal_nan=False)


class TestImaginaryAxis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = json.loads(REFERENCE.read_text())
        cls.energies = np.array(data["energies_Ha"])
        cls.shift = data["shift"]
        cls.amplitudes = np.array(data["amplitudes_real"]) + 1j * np.array(data["amplitudes_imag"])
        cls.axis = ImaginaryAxis(cls.energies, cls.shift, cls.amplitudes)
        cls.pyscf = np.array(data["chi0_real_per_Ha"]) + 1j * np.array(data["chi0_imag_per_Ha"])
        cls.frequencies = data["frequencies_Ha"]
        cls.pin = exact_pin()

    def test_response_matches_pyscf(self):
        np.testing.assert_equal(self.frequencies, [0, 0.17, 1.2, 10])
        check_matrix(self.axis.response(self.frequencies), self.pyscf, 2e-14)

    def test_moments(self):
        check_matrix(self.axis.moments(), self.pin["moments"], 1e-13)

    def test_subtraction(self):
        np.testing.assert_equal(TAIL_HA, (8, 16, 32, 64))
        m1, m3, _, _ = self.axis.moments()
        chi = self.axis.response(TAIL_HA)
        check_matrix(chi, self.pin["chi0"][-len(TAIL_HA) :], 2e-14)
        u = np.array(TAIL_HA, dtype=float)[:, None, None]
        first = chi + m1 / u**2
        second = first - m3 / u**4
        check_matrix(first, self.pin["R1"], 2e-14)
        check_matrix(second, self.pin["R2"], 2e-14)
        check_matrix(u**6 * second, self.axis.scaled_remainder(TAIL_HA), 2e-8)
        for before, after in ((chi, first), (first, second)):
            np.testing.assert_array_less(np.abs(after).max(axis=(1, 2)), np.abs(before).max(axis=(1, 2)))

    def test_scaled_limits(self):
        u = np.array(TAIL_HA, dtype=float)[:, None, None]
        m1, m3, m5, m7 = self.axis.moments()
        chi = self.axis.response(TAIL_HA)
        first = chi + m1 / u**2
        tail = self.axis.scaled_remainder(TAIL_HA)
        check_matrix(tail, self.pin["scaled_R2"], 1e-13)
        for residual, next_moment in ((u**2 * chi + m1, m3), (u**4 * first - m3, m5), (tail + m5, m7)):
            error = np.abs(residual).max(axis=(1, 2))
            bound = np.trace(next_moment).real / np.square(TAIL_HA) + 1e-13
            np.testing.assert_array_less(error, bound)
            np.testing.assert_array_less(error[1:], error[:-1])

    def test_reconstruction_rejects_reversed_third_moment(self):
        u = 8
        m1, m3, _, _ = self.axis.moments()
        base = -m1 / u**2 + self.axis.scaled_remainder([u])[0] / u**6
        expected = self.pin["chi0"][-len(TAIL_HA)]
        check_matrix(base + m3 / u**4, expected, 2e-14)
        wrong = base - m3 / u**4
        with np.testing.assert_raises(AssertionError):
            check_matrix(wrong, expected, 2e-14)
        np.testing.assert_array_less(1e-3, np.max(np.abs(wrong - expected)))

    def test_real_inputs_in_object_arrays(self):
        energies = self.energies.astype(object)
        axis = ImaginaryAxis(energies, self.shift, self.amplitudes)
        check_matrix(axis.response(np.array(self.frequencies, dtype=object)), self.pyscf, 2e-14)

        energies[-1, -1] = np.complex128(energies[-1, -1] + 1j)
        with self.subTest(method="constructor"), np.testing.assert_raises_regex(ValueError, "real energies in Ha"):
            ImaginaryAxis(energies, self.shift, self.amplitudes)
        u = np.array([8, np.complex128(16 + 1j)], dtype=object)
        for evaluate in (axis.response, axis.scaled_remainder):
            with self.subTest(method=evaluate.__name__), np.testing.assert_raises_regex(ValueError, "real u in Ha"):
                evaluate(u)

    def test_invalid_gaps(self):
        with np.testing.assert_raises_regex(ValueError, "real energies in Ha"):
            ImaginaryAxis(self.energies + 1j, self.shift, self.amplitudes)
        for gap in (0, -1, np.nan, np.inf):
            with self.subTest(gap=gap):
                e = self.energies.copy()
                e[1, 2] = e[0, 1] + gap
                with np.testing.assert_raises_regex(ValueError, "gaps"):
                    ImaginaryAxis(e, self.shift, self.amplitudes)

    def test_invalid_frequencies(self):
        for evaluate in (self.axis.response, self.axis.scaled_remainder):
            for u in (8j, 8 + 1j):
                with (
                    self.subTest(method=evaluate.__name__, u=u),
                    np.testing.assert_raises_regex(ValueError, "real u in Ha"),
                ):
                    evaluate(np.array([u]))
        for u in (0, -1, np.nan, np.inf):
            with self.subTest(u=u), np.testing.assert_raises_regex(ValueError, "positive"):
                self.axis.scaled_remainder([8, u])
        for u in (np.nan, np.inf):
            with self.subTest(u=u), np.testing.assert_raises_regex(ValueError, "finite"):
                self.axis.response([u])
