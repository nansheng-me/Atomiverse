"""Pointwise checks and an independent-sample helium energy regression."""

import math
import unittest
from decimal import Decimal

import helium
import numpy as np
import pin


class HeliumTests(unittest.TestCase):
    def test_hamiltonian(self):
        for a in (0.5, 0.0, 3.0, 1e160, np.finfo(float).max):
            for pair in pin.PAIRS:
                with self.subTest(a=a, pair=pair):
                    coarse, fine = (pin.stencil(pair, a, h) for h in pin.STEPS)
                    assert abs(coarse - fine) <= Decimal("1e-13")
                    actual = helium.local_energy(pair, a)
                    assert abs(actual - float(fine)) <= 1e-11
                    assert abs(actual - helium.local_energy(pair[::-1], a)) <= 1e-13

    def test_missing_cross_term_fails_hamiltonian_check(self):
        pair = pin.PAIRS[0]
        reference = float(pin.stencil(pair, 0.5, pin.STEPS[1]))
        without_cross = -4 + 0.5 / (1 + 0.5 * math.sqrt(2))
        with np.testing.assert_raises(AssertionError):
            assert abs(without_cross - reference) <= 1e-11

    def test_product_repulsion(self):
        expected = [-4 + 1 / math.dist(*pair) for pair in pin.PAIRS]
        np.testing.assert_allclose(helium.local_energy(pin.PAIRS, 0), expected, atol=1e-13, rtol=0)

    def test_amplitude_and_cusp(self):
        # The midpoint is fixed and S = 2 along this ray.
        for a in (0.5, 0.0):
            center = helium.amplitude(((1, 0, 0), (1, 0, 0)), a)
            assert abs(center - math.exp(-4)) <= 1e-15
            for u in (1e-4, 5e-5):
                pair = ((1 - u / 2, 0, 0), (1 + u / 2, 0, 0))
                slope = (helium.amplitude(pair, a) / center - 1) / u
                assert abs(slope - a) <= 1e-9

    def test_finite_cusp_energy(self):
        pair = ((1 - 5e-9, 0, 0), (1 + 5e-9, 0, 0))
        assert abs(helium.local_energy(pair) + 3.5) < 1e-08

    def test_tiny_distances(self):
        # A transverse displacement leaves the cusp limit unchanged to float precision.
        assert helium.local_energy(((1, 0, 0), (1, 1e-170, 0))) == -3.5
        assert helium.local_energy(((1e-170, 0, 0), (2e-170, 0, 0))) == -3.5

    def test_large_positions(self):
        far = ((1e308, 0, 0), (-1e308, 0, 0))
        near = ((1e308, 1e308, 0), (1e308, 1e308, 1))
        pairs = [far, pin.PAIRS[0], near]
        with np.errstate(over="raise", invalid="raise"):
            assert helium.amplitude(far) == 0
            assert helium.local_energy(far) == -4
            for a in (0.5, 0.0):
                # The common large coordinates cancel, leaving u = 1 and C ≈ 0.
                reference = float(pin.stencil(pin.PAIRS[0], a, pin.STEPS[1]))
                expected = [-4, reference, -4 + (1 - a) / (1 + a)]
                np.testing.assert_allclose(helium.local_energy(pairs, a), expected, atol=1e-11, rtol=0)
                ordinary = math.exp(-4) * (1 + a * math.sqrt(2))
                np.testing.assert_allclose(helium.amplitude(pairs, a), [0, ordinary, 0], atol=1e-15, rtol=0)

    def test_subnormal_directions(self):
        # At a = 1/2 these separations give J = 1 to float precision.
        # C vanishes on one ray and equals sqrt(2) on equal orthogonal radii.
        for s in (1e-320, math.ulp(0.0)):
            with self.subTest(s=s):
                pairs = np.array([((s, s, 0), (2 * s, 2 * s, 0)), ((s, 0, 0), (0, s, 0))])
                expected = [-3.5, -3.5 + math.sqrt(2)]
                np.testing.assert_allclose(helium.local_energy(pairs), expected, atol=1e-11, rtol=0)

    def test_numpy_coefficients(self):
        pair = ((1, 0, 0), (2, 0, 0))
        h = pin.STEPS[1]
        for a in (np.uint8(1), np.int8(3), np.uint8(16), np.float32(0.3)):
            with self.subTest(a=a):
                assert helium.local_energy(pair, a) == helium.local_energy(pair, float(a))
                assert helium.vmc(64, a, seed=37) == helium.vmc(64, float(a), seed=37)
                assert pin.expectation(a, 12) == pin.expectation(float(a), 12)
                assert pin.stencil(pair, a, h) == pin.stencil(pair, float(a), h)

    def test_numpy_coordinates(self):
        pair = np.asarray(pin.PAIRS[1], dtype=np.float32)
        h = pin.STEPS[1]
        assert pin.stencil(pair, 0.5, h) == pin.stencil(pair.astype(float), 0.5, h)

    def test_large_coefficient_pin(self):
        # In the pure u limit the integrated numerator is -125/32 and norm 3/2.
        with np.errstate(over="raise", invalid="raise"):
            means = pin.expectation([0, 1e160, np.finfo(float).max], 12)
        np.testing.assert_allclose(means, [-2.75, -125 / 48, -125 / 48], atol=1e-12, rtol=0)

    def test_large_coefficients(self):
        pair = ((1, 0, 0), (3, 0, 0))
        for a in (1e160, np.finfo(float).max):
            with self.subTest(a=a):
                estimate = helium.vmc(16, a, seed=37)
                assert estimate.accepted == 16
                assert math.isfinite(estimate.mean)
                assert 0 < estimate.standard_error < math.inf
                # At u = 2 and C = 0 the correction is 1 / (2 + 4a).
                assert helium.local_energy(pair, a) == -4.0
                expected = (2 * math.exp(-8)) * a
                assert math.isclose(helium.amplitude(pair, a), expected, rel_tol=1e-15)

    def test_singular_positions(self):
        for pair in (((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (1, 0, 0))):
            with np.testing.assert_raises(ValueError):
                helium.local_energy(pair)

    def test_sampling_domain(self):
        with np.testing.assert_raises(ValueError):
            helium.vmc(1, seed=98)
        for a in (-0.5, math.nan, math.inf, np.complex128(1 + 1j)):
            with np.testing.assert_raises(ValueError):
                helium.vmc(2, a, seed=98)


class HeliumRegression(unittest.TestCase):
    def test_trial_energies(self):
        states = (0.5, 0.0)
        coarse = pin.expectation(states, 8)
        fine = pin.expectation(states, 12)
        np.testing.assert_allclose(coarse, fine, atol=1e-12, rtol=0)
        # Order-12 pin and analytic 1s product expectation -4 + 5Z/8.
        np.testing.assert_allclose(fine, [-2.876582278481015, -2.75], atol=1e-12, rtol=0)
        for a, reference, limit in zip(states, fine, (0.015, 0.04), strict=True):
            with self.subTest(a=a):
                estimate = helium.vmc(65536, a, seed=98)
                assert estimate.accepted == 65536
                if a == 0:
                    assert estimate.proposals == estimate.accepted
                else:
                    assert estimate.proposals > estimate.accepted
                assert math.isfinite(estimate.standard_error)
                assert estimate.standard_error > 0
                error = abs(estimate.mean - reference)
                assert error <= 5 * estimate.standard_error
                assert error < limit
