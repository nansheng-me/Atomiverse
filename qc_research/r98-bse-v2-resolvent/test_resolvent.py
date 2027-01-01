"""Full-spectrum retarded TDA response and checks against the dense pin."""

import unittest
import warnings

import numpy as np
import pin
from scipy.integrate import IntegrationWarning, quad


class Spectrum:
    """All real singlet poles and their isotropic length-gauge weights."""

    def __init__(self, h, d):
        self.energy, vectors = np.linalg.eigh(h)
        self.weight = np.sum((vectors.T @ d) ** 2, axis=1) / 3

    def response(self, omega, eta):
        """Return the two branches and their sum in atomic units."""
        z = np.ascontiguousarray(omega + 1j * eta)[:, None]
        resonant = np.sum(self.weight / (self.energy - z), axis=1)
        antiresonant = np.sum(self.weight / (self.energy + z), axis=1)
        return resonant, antiresonant, resonant + antiresonant

    def absorption(self, omega, eta):
        """Pair the two Lorentzians before evaluation to preserve the far tail."""
        e = self.energy
        denominator = ((e - omega) ** 2 + eta**2) * ((e + omega) ** 2 + eta**2)
        return np.sum(4 * self.weight * e * omega * eta / denominator)


class TestResolvent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spectrum = Spectrum(pin.H, pin.D)
        cls.response = cls.spectrum.response(pin.OMEGA, pin.ETA)
        cls.reference = pin.direct_response(pin.H, pin.D, pin.OMEGA, pin.ETA)

    def test_analytic_poles_and_strengths(self):
        e, w = self.spectrum.energy, self.spectrum.weight
        np.testing.assert_allclose(e, [0.50, 0.60], rtol=0, atol=1e-12)
        np.testing.assert_allclose(w, [7 / 24, 5 / 12], rtol=0, atol=1e-12)
        np.testing.assert_allclose(2 * e * w, [7 / 24, 1 / 2], rtol=0, atol=1e-12)

    def test_single_pole(self):
        pole = Spectrum([[0.5]], [[1.0, 1.0, 1.0]])
        r, a, _ = pole.response(pin.OMEGA, pin.ETA)
        z = pin.OMEGA + 1j * pin.ETA
        np.testing.assert_allclose(r, 1 / (0.5 - z), rtol=0, atol=1e-12)
        np.testing.assert_allclose(a, 1 / (0.5 + z), rtol=0, atol=1e-12)

    def test_both_branches_and_sum(self):
        np.testing.assert_allclose(self.response, self.reference, rtol=0, atol=1e-12)

    def test_retarded_symmetry_and_absorption(self):
        r, a, alpha = self.response
        positive = pin.OMEGA > 0
        np.testing.assert_array_less(0, r.imag[positive])
        np.testing.assert_array_less(a.imag[positive], 0)
        np.testing.assert_array_less(0, alpha.imag[positive])
        np.testing.assert_allclose(alpha[::-1], alpha.conj(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(alpha[pin.OMEGA == 0].item(), pin.moments()["static_au"], rtol=0, atol=1e-12)
        paired = [self.spectrum.absorption(w, pin.ETA) for w in pin.OMEGA]
        np.testing.assert_allclose(paired, alpha.imag, rtol=0, atol=1e-12)

    def test_wrong_antiresonant_damping(self):
        r, a, _ = self.response
        # For real poles and weights, conjugating A reverses only its damping.
        wrong = r + a.conj()
        with np.testing.assert_raises(AssertionError):
            np.testing.assert_allclose(wrong, self.reference[2], rtol=0, atol=1e-12)
        np.testing.assert_array_less(0.09, abs(wrong[pin.OMEGA == 0].imag.item()))

    def test_half_line_moments(self):
        expected = pin.moments()
        for key, factor in (
            ("strength", lambda w: 2 * w),
            ("static_au", lambda w: 2 / w),
            ("area_e2_bohr2", lambda w: 1),
        ):
            with self.subTest(moment=key), warnings.catch_warnings():
                warnings.simplefilter("error", IntegrationWarning)
                value, error = quad(
                    lambda w, scale: scale(w) * self.spectrum.absorption(w, pin.ETA) / np.pi,
                    0,
                    np.inf,
                    args=(factor,),
                    epsabs=1e-12,
                    epsrel=1e-12,
                    limit=150,
                )
                np.testing.assert_equal(np.isfinite([value, error]), True)
                np.testing.assert_array_less(error, 1e-10)
                np.testing.assert_array_less(abs(value - expected[key]), 1e-10)
