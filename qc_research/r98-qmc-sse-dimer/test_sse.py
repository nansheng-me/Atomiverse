"""Dimer SSE checks against dense diagonalization and a Poisson mixture."""

import unittest
from fractions import Fraction
from math import log, sqrt

import numpy as np
from pin import CASES, hamiltonian, reference
from sse import Dimer

ATOL = 2e-14
DRAWS = 131072
ALPHA = 1e-8


class DimerTests(unittest.TestCase):
    def test_rotated_projector(self):
        # Rotation of spin two, up to a global phase.
        rotation = np.diag([1, -1, 1, -1])
        for j in (1, 2):
            rotated = rotation @ hamiltonian(j) @ rotation
            projector = (j / 4 * np.eye(4) - rotated) / j
            expected = np.zeros((4, 4))
            expected[1:3, 1:3] = 0.5
            np.testing.assert_array_equal(projector, expected)
            np.testing.assert_array_equal(projector @ projector, projector)

    @staticmethod
    def assert_probabilities(actual, expected):
        np.testing.assert_allclose(actual.sum(), 1, rtol=0, atol=ATOL)
        np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=0)

    def test_order_law_and_energy(self):
        for case in CASES:
            with self.subTest(case=case):
                model = Dimer(*case)
                pin = reference(*case)
                self.assert_probabilities(model.probabilities, pin["probabilities"])
                np.testing.assert_allclose(model.energy, pin["finite_energy"], rtol=0, atol=ATOL)

    def test_high_temperature_energy(self):
        j, beta = 2**60, 2.0**-120
        x = j * Fraction(beta)
        # Differentiate the exact partition polynomial W = 4 + x + x²/2.
        expected = Fraction(j, 4) - j * (1 + x) / (4 + x + x**2 / 2)
        assert Dimer(j, beta, 2).energy == float(expected)

    def test_sample_energy_near_cancellation(self):
        j, beta = 4 * (2**53 - 1), (1 + 2.0**-52) * 2.0**-53
        counts, energy = Dimer(j, beta, 64).sample(1, seed=3)
        assert counts.sum() == counts[1] == 1
        # For order one, J/4 - 1/beta simplifies to (2**52 - 1) / (2**52 + 1).
        assert energy == (2**52 - 1) / (2**52 + 1)

    def test_sample_energy_near_float_limit(self):
        j, beta = 1.6e308, 2.4e-308
        counts, energy = Dimer(j, beta, 5).sample(1, seed=4)
        np.testing.assert_array_equal(counts, [0, 0, 0, 0, 0, 1])
        assert energy == float(Fraction(j) / 4 - 5 / Fraction(beta))

    def test_probabilities_stay_read_only(self):
        probabilities = Dimer(2, 2, 26).probabilities
        with np.testing.assert_raises(ValueError):
            probabilities.setflags(write=True)

    @staticmethod
    def assert_accurate_cutoff(model):
        assert model.tail_bound <= 1e-12
        assert model.bias_bound <= 1e-12

    def test_truncation_bounds(self):
        for case in CASES:
            with self.subTest(case=case):
                model = Dimer(*case)
                pin = reference(*case)
                for value, bound in (
                    (pin["tail"], model.tail_bound),
                    (pin["bias"], model.bias_bound),
                ):
                    assert value > 0
                    assert value <= bound * (1 + 1e-12)
                if case[2] == 6:
                    assert pin["tail"] > 1e-12
                    assert pin["bias"] > 1e-12
                    with np.testing.assert_raises(AssertionError):
                        self.assert_accurate_cutoff(model)
                else:
                    self.assert_accurate_cutoff(model)

    def test_identity_trace_one_fails(self):
        case = (1, 1, 26)
        wrong = Dimer(*case).probabilities.copy()
        wrong[0] /= 4
        wrong /= wrong.sum()
        expected = reference(*case)["probabilities"]
        with np.testing.assert_raises(AssertionError):
            self.assert_probabilities(wrong, expected)

    def test_sample_histogram_and_energy(self):
        t = log(2 / ALPHA)
        for j, beta, seed in ((1, 1, 9801), (2, 2, 9802)):
            with self.subTest(j=j, beta=beta, seed=seed):
                cutoff = 26
                pin = reference(j, beta, cutoff)
                model = Dimer(j, beta, cutoff)
                counts, energy = model.sample(DRAWS, seed)
                assert counts.shape == (cutoff + 1,)
                assert np.issubdtype(counts.dtype, np.integer)
                assert np.all(counts >= 0)
                assert counts.sum() == DRAWS
                mean = (np.arange(cutoff + 1) @ counts) / DRAWS
                assert energy == j / 4 - mean / beta

                observed = counts / DRAWS
                q = np.array(pin["probabilities"])
                cdf_error = np.max(np.abs(observed.cumsum() - q.cumsum()))
                assert cdf_error <= sqrt(t / (2 * DRAWS))
                log_bins = log(2 * (cutoff + 1) / ALPHA)
                limits = np.sqrt(2 * q * (1 - q) * log_bins / DRAWS)
                limits += 2 * log_bins / (3 * DRAWS)
                assert np.all(np.abs(observed - q) <= limits)

                limit = (sqrt(2 * pin["variance"] * t / DRAWS) + 2 * cutoff * t / (3 * DRAWS)) / beta
                np.testing.assert_allclose(energy, pin["finite_energy"], rtol=0, atol=limit)
                np.testing.assert_allclose(energy, pin["energy"], rtol=0, atol=limit + model.bias_bound)
                with np.testing.assert_raises(AssertionError):
                    np.testing.assert_allclose(-mean / beta, pin["finite_energy"], rtol=0, atol=limit)

    def test_reject_invalid_parameters(self):
        for args in (
            (0, 1, 2),
            (1, -1, 2),
            (np.inf, 1, 2),
            (1, np.nan, 2),
            (1, 1, 0),
            (1, 1, 1.5),
            (1, 1, True),
            (2, 2, 3),
            (2, 2, 2),
        ):
            with self.subTest(args=args), np.testing.assert_raises(ValueError):
                Dimer(*args)

    def test_reject_invalid_draws_or_seed(self):
        model = Dimer(1, 1, 1)
        for args in ((0, 1), (1.5, 1), (True, 1), (1, -1), (1, None)):
            with self.subTest(args=args), np.testing.assert_raises(ValueError):
                model.sample(*args)
