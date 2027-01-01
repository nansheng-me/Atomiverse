"""Check the inverse against the thermal trace, including its one-sided limits."""

import unittest

import numpy as np
from fixtures.dmft.dmft import anderson_ed
from pin import DECKS, FRACTIONS, thermal_trace
from transform import atom_tau

ROUNDING = 2e-13
TARGET = 5e-11


class TestAtomTail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = {}
        # The extra cases are exact in float32, but 2 / beta or (u / 2)**2 is not.
        for beta, u in (*DECKS, (6, 2), (4, 2 + 2**-12)):
            z = 1j * np.pi * (2 * np.arange(256) + 1) / beta
            cls.samples[beta, u] = anderson_ed(z, beta, u, [], [])

    def test_ed_two_poles(self):
        for (beta, u), samples in self.samples.items():
            with self.subTest(beta=beta, u=u):
                z = 1j * np.pi * (2 * np.arange(samples.size) + 1) / beta
                np.testing.assert_allclose(samples, z / (z**2 - (u / 2) ** 2), atol=1e-13, rtol=0)

    def test_trace_and_cutoff(self):
        for (beta, u), samples in self.samples.items():
            with self.subTest(beta=beta, u=u):
                tau = beta * np.array(FRACTIONS)
                reference = np.array([thermal_trace(beta, u, t) for t in tau])
                errors = []
                for n in (64, 128, 256):
                    values = atom_tau(samples[:n], beta, u, tau)
                    bound = (2 / beta) * (u / 2) ** 4 * (beta / (2 * np.pi)) ** 5 / (4 * n**4)
                    assert np.isfinite(values).all()
                    np.testing.assert_allclose(values, reference, atol=bound + ROUNDING, rtol=0, err_msg=f"N={n}")
                    errors.append(np.max(np.abs(values - reference)))
                assert errors[-1] < TARGET
                if u:
                    assert errors[0] > errors[1] > errors[2]

    def test_float32_parameters(self):
        for (beta, u), samples in self.samples.items():
            with self.subTest(beta=beta, u=u):
                tau = beta * np.array(FRACTIONS)
                expected = atom_tau(samples, beta, u, tau)
                actual = atom_tau(samples, np.float32(beta), np.float32(u), tau)
                np.testing.assert_array_equal(actual, expected)

    def test_reflection_endpoints_and_free_limit(self):
        for (beta, u), samples in self.samples.items():
            with self.subTest(beta=beta, u=u):
                tau = beta * np.array(FRACTIONS)
                values = atom_tau(samples, beta, u, tau)
                reflected = atom_tau(samples, beta, u, beta - tau)
                np.testing.assert_allclose(values, reflected, atol=ROUNDING, rtol=0)
                np.testing.assert_allclose(values[0] + values[-1], -1, atol=ROUNDING, rtol=0)
                if u == 0:
                    np.testing.assert_allclose(values, -0.5, atol=ROUNDING, rtol=0)

    def test_linear_tail_fails_on_interior(self):
        beta, u = 8, 2
        tau = beta * np.array(FRACTIONS[1:-1])
        reference = np.array([thermal_trace(beta, u, t) for t in tau])
        samples = self.samples[beta, u]
        # Keep the interacting ED vector. Zero only the transform's cubic moment.
        corrected = atom_tau(samples, beta, u, tau)
        linear = atom_tau(samples, beta, 0, tau)
        assert np.isfinite(linear).all()
        np.testing.assert_array_less(np.abs(corrected - reference), TARGET)
        with np.testing.assert_raises(AssertionError):
            np.testing.assert_array_less(np.abs(linear - reference), TARGET)
        assert np.max(np.abs(linear - reference)) > 1e-7

    def test_invalid_transform_inputs(self):
        for samples, beta, u, tau in (
            ([], 4, 2, [0]),
            ([np.nan], 4, 2, [0]),
            ([1j], 0, 2, [0]),
            ([1j], 4, -1, [0]),
            ([1j], np.array([4]), 2, [0]),
            ([1j], 4, np.array([2]), [0]),
            ([-1j], np.complex128(6 + 2j), 2, [3]),
            ([-1j], 6, np.complex128(2 + 1j), [3]),
            ([1j], 4, 2, [-0.1]),
            ([1j], 4, 2, [4.1]),
            ([1j], 4, 2, np.array([1j])),
        ):
            with self.subTest(samples=samples, beta=beta, u=u, tau=tau), np.testing.assert_raises(ValueError):
                atom_tau(samples, beta, u, tau)
