"""Compare the sector continued fraction with a full-space Lehmann sum."""

import unittest

import numpy as np
from pin import DenseRing
from scipy.integrate import quad_vec
from spin_dynamics import XXZRing

# pin.py, NumPy 2.6.0, periodic L=8, Delta=0.7, eta=0.08. Columns are M0 and Szz(1).
PINS = {
    np.pi: (0.733805828801556, 0.10453978535058273),
    3 * np.pi / 4: (0.35332268728063504, 0.04288554828304346),
}
OMEGA = np.linspace(0, 5, 251)
ETA = 0.08
Z = OMEGA + 1j * ETA


class SpinDynamicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dense = DenseRing()
        cls.ring = XXZRing()
        cls.transitions = {q: cls.dense.transitions(q) for q in PINS}
        cls.responses = {q: cls.ring.response(q) for q in PINS}

    def test_ground_state(self):
        np.testing.assert_allclose(self.dense.energy, -3.3019623364002495, rtol=0, atol=1e-12)
        np.testing.assert_allclose(self.dense.gap, 0.40724936417681956, rtol=0, atol=1e-12)
        np.testing.assert_allclose(self.ring.energy, self.dense.energy, rtol=0, atol=1e-12)
        assert self.ring.residual <= 1e-12

    def test_static_weight(self):
        for q, (moment, sample) in PINS.items():
            with self.subTest(q=q):
                static, weights = self.transitions[q]
                np.testing.assert_allclose(weights.sum(), moment, rtol=0, atol=1e-12)
                np.testing.assert_allclose(weights.sum(), static, rtol=0, atol=1e-12)
                np.testing.assert_allclose(weights.sum(), self.responses[q].moment, rtol=0, atol=1e-12)
                value = -self.dense.green(weights, 1 + 1j * ETA).imag / np.pi
                np.testing.assert_allclose(value, sample, rtol=0, atol=1e-12)

    @staticmethod
    def checked_spectrum(response):
        spectrum = response.szz(OMEGA, ETA)
        assert np.isfinite(spectrum).all()
        assert spectrum.min() >= -1e-13
        return spectrum

    def test_frequency_grid(self):
        for q, response in self.responses.items():
            with self.subTest(q=q):
                reference = self.dense.green(self.transitions[q][1], Z)
                actual = response.green(Z)
                assert np.isfinite(actual).all()
                np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-10, strict=True)
                np.testing.assert_allclose(
                    self.checked_spectrum(response), -reference.imag / np.pi, rtol=0, atol=1e-10, strict=True
                )

    def test_two_step_resolvent_at_tail_pole(self):
        response = self.ring.response(np.pi, max_steps=2)
        t = np.diag(response.alpha) + np.diag(response.beta, 1) + np.diag(response.beta, -1)
        pole = response.alpha[-1]
        for z in (pole, np.array([pole, 0.5 + 1j * ETA])):
            with self.subTest(z=z), np.errstate(divide="raise", invalid="raise"):
                inverse = np.linalg.inv(z[..., None, None] * np.eye(2) - t)
                reference = response.moment * inverse[..., 0, 0]
                np.testing.assert_allclose(response.green(z), reference, rtol=0, atol=1e-12)

    def test_float32_frequencies_preserve_width(self):
        response = self.responses[np.pi]
        weights = self.transitions[np.pi][1]
        for omega in (np.float32(0.5), np.array([0.5, 1, 1.5], dtype=np.float32)):
            with self.subTest(omega=omega):
                reference = self.dense.green(weights, omega.astype(np.float64) + 1j * ETA)
                np.testing.assert_allclose(
                    response.szz(omega, ETA), -reference.imag / np.pi, rtol=0, atol=1e-10, strict=True
                )

    def test_full_line_sum_rule(self):
        for q, response in self.responses.items():
            with self.subTest(q=q):
                area, error, info = quad_vec(response.szz, -np.inf, np.inf, epsabs=1e-11, epsrel=0, full_output=True)
                assert info.success, info.message
                assert error <= 1e-11
                np.testing.assert_allclose(area, self.transitions[q][1].sum(), rtol=0, atol=1e-10)

    def test_conserved_uniform_probe(self):
        response = self.ring.response(0)
        _, weights = self.dense.transitions(0)
        assert weights.sum() <= 1e-12
        assert response.alpha == ()
        assert response.moment == 0
        np.testing.assert_allclose(response.green(Z), 0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(response.szz(OMEGA), 0, rtol=0, atol=1e-12)

    def test_one_pole_preserves_weight_but_fails_grid(self):
        truncated = self.ring.response(np.pi, max_steps=1)
        weights = self.transitions[np.pi][1]
        assert len(truncated.alpha) == 1
        np.testing.assert_allclose(truncated.moment, weights.sum(), rtol=0, atol=1e-12)
        reference = self.dense.green(weights, Z)
        spectrum = self.checked_spectrum(truncated)
        assert spectrum.shape == reference.shape
        with np.testing.assert_raises(AssertionError):
            np.testing.assert_allclose(spectrum, -reference.imag / np.pi, rtol=0, atol=1e-10, strict=True)

    def test_invalid_width(self):
        for eta in (0, -0.08, np.nan, np.inf):
            with self.subTest(eta=eta), np.testing.assert_raises(ValueError):
                self.responses[np.pi].szz(OMEGA, eta)

    def test_invalid_truncation(self):
        for steps in (0, 71):
            with self.subTest(steps=steps), np.testing.assert_raises(ValueError):
                self.ring.response(np.pi, max_steps=steps)
