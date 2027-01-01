"""Signed dielectric response and whole-axis dispersion regression."""

import unittest
from functools import partial
from unittest.mock import patch

import numpy as np
import pin
from dielectric import Lorentz, kk_real
from numpy.testing import assert_allclose
from scipy.integrate import IntegrationWarning

# NumPy 2.6.0 complex LU and frictional power, with no import of dielectric.
# "$py" -B qc_research/spec-dielectric/pin.py, lines 1-6 and 12-17.
# Each row is (omega, Re epsilon, Im epsilon, longitudinal loss). Test both signs.
PINS = (
    (
        (0.0, 2.25, 0.0, 0.0),
        (0.5, 2.621621621621622, 0.2702702702702703, 0.03891050583657587),
        (0.95, 2.849042290915988, 4.5040773753081735, 0.1585733076055097),
        (1.0, 1.0, 5.0, 0.19230769230769226),
        (1.05, -0.6134109869353073, 4.131906186053831, 0.23680008660117458),
        (2.0, 0.5945945945945945, 0.06756756756756757, 0.18867924528301888),
    ),
    (
        (0.0, 2.3333333333333335, 0.0, 0.0),
        (0.75, 2.4235294117647057, 0.09411764705882354, 0.016000000000000007),
        (1.4249999999999998, 2.2960357773153106, 0.9614837211950225, 0.15517234338822875),
        (1.5, 2.0, 1.0, 0.19999999999999996),
        (1.5750000000000002, 1.7431198408596082, 0.8771517629184086, 0.23035282374169774),
        (3.0, 1.8941176470588235, 0.023529411764705882, 0.006557377049180329),
    ),
)
# Repeat the first oscillator in rad/s to resolve both tails at optical frequencies.
KK_CASES = (*pin.CASES, (1.0, 1e15, 2.5e14, 1.25e30))
check = partial(assert_allclose, atol=1e-12, rtol=0, equal_nan=False)
check_kk = partial(assert_allclose, atol=1e-9, rtol=0, equal_nan=False, err_msg="KK real part mismatch")


def check_positive(epsilon, loss):
    if not np.all(epsilon.imag > 0):
        raise AssertionError("absorption sign at positive frequency")
    if not np.all(loss > 0):
        raise AssertionError("longitudinal loss sign at positive frequency")


def check_error_estimate(error):
    if not 0 <= error <= 1e-10:
        raise AssertionError(f"excessive KK error estimate {error}")


class TestDielectric(unittest.TestCase):
    def test_signed_response_and_power(self):
        for case, rows in zip(pin.CASES, PINS, strict=True):
            with self.subTest(case=case):
                model = Lorentz(*case)
                omega = model.natural * pin.PROBES
                expected = np.array(rows)
                negative = expected[1:] * [-1, 1, -1, -1]
                reference, power, loss = pin.solve(omega, *case)
                check(np.column_stack((omega, reference.real, reference.imag, loss)), np.vstack((expected, negative)))
                check(power, reference.imag)

                epsilon, longitudinal = model.response(omega)
                check(epsilon.real, reference.real)
                check(epsilon.imag, reference.imag)
                check(epsilon.imag, power)
                check(longitudinal, loss)
                check_positive(epsilon[omega > 0], longitudinal[omega > 0])
                check([epsilon[0].imag, longitudinal[0]], 0)
                check(epsilon[omega < 0], epsilon[omega > 0].conj())
                check(longitudinal[omega < 0], -longitudinal[omega > 0])

    def test_exact_resonance_has_no_real_polarization(self):
        natural = 95.97
        model = Lorentz(1, natural, natural / 10000, natural * natural)
        probes = [natural, -natural]
        np.testing.assert_equal(model.epsilon(probes).real, model.background)
        for omega in probes:
            np.testing.assert_equal(model.epsilon(omega).real, model.background)

    def test_kk_whole_axis(self):
        for case in KK_CASES:
            model = Lorentz(*case)
            omega = model.natural * pin.PROBES[pin.PROBES >= 0]
            reference, _, _ = pin.solve(omega, *case)
            for w, target in zip(omega, reference.real, strict=True):
                with self.subTest(case=case, omega=w):
                    values = []
                    for factor in (8, 16):
                        value, error = kk_real(
                            lambda x, model=model: model.epsilon(x).imag, w, model.background, factor * model.natural
                        )
                        check_kk(value, target)
                        check_kk(value, model.epsilon(w).real)
                        check_error_estimate(error)
                        values.append(value)
                    check_kk(*values)

    def test_kk_high_frequency_on_and_between_band_edges(self):
        case = pin.CASES[0]
        model = Lorentz(*case)
        probes = np.array([10000.0, -10000.0])
        reference, _, _ = pin.solve(probes, *case)
        for w, target in zip(probes, reference.real, strict=True):
            for radius in (20000, 30000):
                with self.subTest(omega=w, radius=radius):
                    value, error = kk_real(lambda x: model.epsilon(x).imag, w, model.background, radius)
                    check_kk(value, target)
                    check_error_estimate(error)

    def test_kk_reject_unresolved_peak(self):
        model = Lorentz(*pin.CASES[0])
        # Absorption underflows at this split and its neighboring octaves.
        with np.testing.assert_raises_regex(ArithmeticError, "unresolved absorption peak"):
            kk_real(lambda x: model.epsilon(x).imag, 0, model.background, 1e120)

    def test_kk_reject_missed_narrow_line(self):
        for damping, omega, radius in ((1e-12, 10000, 20000), (1e-16, 0, 2)):
            model = Lorentz(1, 1, damping, 1.25)
            with (
                self.subTest(omega=omega),
                np.testing.assert_raises_regex(ArithmeticError, "unresolved absorption peak"),
            ):
                kk_real(lambda x, model=model: model.epsilon(x).imag, omega, model.background, radius)

    def test_kk_dc_with_resonance_far_from_split(self):
        for case in KK_CASES:
            model = Lorentz(*case)
            reference, _, _ = pin.solve(np.array([0.0]), *case)
            for radius in (1e-15, 1e15 * model.natural):
                with self.subTest(case=case, radius=radius):
                    value, error = kk_real(lambda x, model=model: model.epsilon(x).imag, 0, model.background, radius)
                    check_kk(value, reference[0].real)
                    check_kk(value, model.background + model.strength / model.natural**2)
                    check_error_estimate(error)

    def test_conjugation_reverses_resonant_sign(self):
        model = Lorentz(*pin.CASES[0])
        epsilon, loss = model.response(model.natural)
        check_positive(epsilon, loss)
        wrong = epsilon.conjugate()
        with np.testing.assert_raises_regex(AssertionError, "^absorption sign at positive frequency$"):
            check_positive(wrong, -(1 / wrong).imag)
        with np.testing.assert_raises_regex(AssertionError, "^longitudinal loss sign at positive frequency$"):
            check_positive(epsilon, -loss)

    def test_half_absorption_breaks_dispersion_at_dc(self):
        model = Lorentz(*pin.CASES[0])
        target = model.epsilon(0).real
        value, _ = kk_real(lambda x: 0.5 * model.epsilon(x).imag, 0, model.background, 8 * model.natural)
        check_kk(target - value, model.strength / (2 * model.natural**2))
        with np.testing.assert_raises_regex(AssertionError, "KK real part mismatch"):
            check_kk(value, target)

    def test_reject_invalid_parameters(self):
        for index in range(4):
            for bad in (0, -1, np.nan, np.inf, -np.inf, 1j):
                values = list(pin.CASES[0])
                values[index] = bad
                with self.subTest(values=values), np.testing.assert_raises_regex(ValueError, "positive finite real"):
                    Lorentz(*values)

    def test_reject_invalid_probes(self):
        model = Lorentz(*pin.CASES[0])
        for bad in (np.nan, np.inf, -np.inf, 1j):
            for omega in (bad, np.array([0, bad])):
                with self.subTest(omega=omega), np.testing.assert_raises(ValueError):
                    model.response(omega)
        for probe, radius in ((1, 1), (-2, 1), (0, np.inf), (np.nan, 1)):
            with (
                self.subTest(probe=probe, radius=radius),
                np.testing.assert_raises_regex(ValueError, "strictly inside"),
            ):
                kk_real(lambda x: model.epsilon(x).imag, probe, 1, radius)

    def test_reject_nonfinite_spectrum(self):
        with np.testing.assert_raises((IntegrationWarning, ArithmeticError)):
            kk_real(lambda x: np.nan, 0, 1, 8)

    def test_reject_excessive_combined_error(self):
        # Each contribution divided by pi is below the bound, their sum is above it.
        with (
            patch("dielectric.quad", return_value=(0.0, 1.2e-10)),
            np.testing.assert_raises_regex(ArithmeticError, "unreliable KK reconstruction"),
        ):
            kk_real(lambda x: 0.0, 0, 1, 8)
