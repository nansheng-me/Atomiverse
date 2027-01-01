"""Exact arithmetic checks and a common-draw hydrogen regression."""

import unittest
from decimal import Decimal
from fractions import Fraction
from math import exp, inf, isfinite, log, nan, nextafter, ulp

import numpy as np
import pin
from numpy.testing import assert_allclose, assert_raises
from reweight import HydrogenSample


class TestHydrogenSample(unittest.TestCase):
    def test_exact_discrete_weights_and_missing_factor(self):
        radii = log(2) * np.array([1, 2, 3])
        result = HydrogenSample(radii, 1).reweight(1.5)
        expected = (pin.DISCRETE_ENERGY, pin.DISCRETE_ESS)
        assert_allclose((result.energy, result.ess), expected, rtol=0, atol=1e-12)
        assert not result.collapsed

        # Deliberately use the wavefunction ratio instead of its square.
        wrong = np.exp(-0.5 * radii)
        energy = np.average(0.5 / radii - 9 / 8, weights=wrong)
        ess = wrong.sum() ** 2 / np.dot(wrong, wrong)
        assert abs(energy - pin.DISCRETE_ENERGY) > 0.05
        with assert_raises(AssertionError):
            assert_allclose((energy, ess), expected, rtol=0, atol=1e-12)

    def test_identity_uses_uniform_weights_for_nonconstant_energy(self):
        result = HydrogenSample([1, 2, 4], 2).reweight(2)
        assert_allclose((result.energy, result.ess), (-2 + 7 / 12, 3), rtol=0, atol=1e-12)

    def test_ground_state_is_constant_with_different_proposal(self):
        radii = np.array([1.0, 2.0, 4.0])
        sample = HydrogenSample(radii, 1.5)
        radii[:] = 8  # Mutating the input must not turn the weights uniform.
        result = sample.reweight(1)
        assert_allclose(result.energy, -0.5, rtol=0, atol=1e-12)
        assert 1 < result.ess < 3

    def test_invalid_radii(self):
        for radii in ([], 1, [[1]], [1, 0], [-1], [nan], [inf], [1j], [1e-320]):
            with self.subTest(radii=radii), assert_raises(ValueError):
                HydrogenSample(radii, 1)

    def test_invalid_exponents(self):
        sample = HydrogenSample([1], 1)
        for value in (0, -1, nan, inf, 1j, True, [1]):
            with self.subTest(a=value), assert_raises(ValueError):
                HydrogenSample([1], value)
            with self.subTest(b=value), assert_raises(ValueError):
                sample.reweight(value)

    def test_nonfinite_log_weight_or_local_energy(self):
        with assert_raises(ValueError):
            HydrogenSample([1e308], 1).reweight(2)
        with assert_raises(ValueError):
            HydrogenSample([1], 1).reweight(1e200)
        with assert_raises(ValueError):
            HydrogenSample([1e-308, 1], 3).reweight(3)

    def test_tiny_weights_preserve_the_inverse_radius_term(self):
        r = 1e-308
        # The small weight can vanish during normalization or already in exp.
        cases = ((735.5, 1, 1, False), (735.5, 1, 32768, False), (746.0, 65536, 1, True))
        for s, copies, repeats, collapsed in cases:
            with self.subTest(s=s, copies=copies, repeats=repeats):
                w = copies * (Decimal(r) - Decimal(s)).exp()
                inverse_mean = (w / Decimal(r) + 1 / Decimal(s)) / (1 + w)
                expected = float(inverse_mean / 2 - Decimal(9) / 8)
                radii = ([r] * copies + [s]) * repeats
                result = HydrogenSample(radii, 2).reweight(1.5)
                assert_allclose(result.energy, expected, rtol=0, atol=1e-12)
                assert result.ess == repeats
                assert result.collapsed == collapsed

    def test_repeated_finite_local_energy_near_float_limit(self):
        r = nextafter(2.0**-1022, inf)
        expected = float(4 / Fraction(r) - Fraction(25, 2))
        for n in (1, 11):
            with self.subTest(n=n):
                result = HydrogenSample([r] * n, 5).reweight(5)
                assert result.energy == expected
                assert result.ess == n
                assert not result.collapsed

    def test_collapse_with_underflow_traps(self):
        sample = HydrogenSample(np.arange(1, 51), 1)
        with np.errstate(under="raise"):
            result = sample.reweight(900)
        assert result.energy == 899 - 900**2 / 2
        assert result.ess == 1
        assert result.collapsed

    def test_subnormal_inverse_radius_with_underflow_traps(self):
        with np.errstate(under="raise"):
            result = HydrogenSample([1e308], 1).reweight(1)
        assert result.energy == -0.5

    def test_adjacent_radii_preserve_log_weight_gap(self):
        r = 1.5
        s = nextafter(r, 2)
        large = 1 + 5 * 2**49
        # The two leading log weights differ by 1.25. All other weights underflow.
        t = exp(-1.25)
        expected = (1 + t) ** 2 / (1 + t * t)
        for a, b, tail in ((1, large, range(2, 16)), (large, 1, [1] * 14)):
            with self.subTest(a=a, b=b):
                result = HydrogenSample([r, s, *tail], a).reweight(b)
                assert_allclose(result.ess, expected, rtol=0, atol=1e-12)
                assert result.collapsed

    def test_equal_weights_at_collapse_threshold(self):
        result = HydrogenSample([1] * 5 + [2] * 45, 1).reweight(1000)
        assert result.ess == 5
        assert not result.collapsed

    def test_finite_local_energy_at_extreme_exponents(self):
        for k, m in ((54, 53), (512, 512)):
            with self.subTest(k=k, m=m):
                # At r = 2**(-m), evaluate the radial Laplacian and Coulomb
                # term entirely in integers before rounding the final energy.
                b = 2**k
                expected = float((b - 1) * 2**m - b * b // 2)
                result = HydrogenSample([2.0**-m], float(b)).reweight(float(b))
                assert result.energy == expected
                assert result.ess == 1
                assert not result.collapsed

    def test_rounded_reciprocal_preserves_local_energy(self):
        for k in (54, 512):
            with self.subTest(k=k):
                b = 3 * 2 ** (k - 1)
                r = 2 / b
                # The stored radius has b*r/2 = 1 - 2**-54 even though 1/r rounds to b/2.
                expected = float((b - 1) / Fraction(r) - b * b // 2)
                result = HydrogenSample([r], b).reweight(b)
                assert result.energy == expected
                assert result.ess == 1
                assert not result.collapsed

    def test_rounded_reciprocal_cannot_hide_overflow(self):
        b = 3 * 2**539
        r = 2 / b
        with assert_raises(OverflowError):
            float((b - 1) / Fraction(r) - b * b // 2)
        with assert_raises(ValueError):
            HydrogenSample([r], b).reweight(b)

    def test_local_energy_near_its_zero(self):
        for b in (100000009, 10**12):
            with self.subTest(b=b):
                # Round the root to a stored radius before evaluating the reference.
                r = 2 * (b - 1) / (b * b)
                expected = float((b - 1) / Fraction(r) - Fraction(b * b, 2))
                result = HydrogenSample([r], b).reweight(b)
                assert result.energy == expected
                assert result.ess == 1
                assert not result.collapsed

    def test_equal_weights_preserve_cancelling_local_energies(self):
        # The mean inverse radius is (b + 1)/2, so twice the energy is
        # (b - 1)(b + 1) - b**2 = -1 even when both local values round.
        for b, pairs in ((2**54, 1), (2**512, 1), (8, 5)):
            with self.subTest(b=b, pairs=pairs):
                radii = [1 / b, 1.0] * pairs
                result = HydrogenSample(radii, b).reweight(b)
                assert result.energy == -0.5
                assert result.ess == len(radii)
                assert not result.collapsed

    def test_finite_half_square(self):
        result = HydrogenSample([1], 1).reweight(1.5e154)
        # At one bohr the linear term is smaller than one unit in the last place.
        expected = -1.125e308
        assert_allclose(result.energy, expected, rtol=0, atol=ulp(expected))
        assert result.ess == 1
        assert not result.collapsed

    def test_collapse_threshold(self):
        # Only the first radius has representable weight after shifting.
        for n in (9, 10, 11):
            with self.subTest(n=n):
                result = HydrogenSample(np.arange(1, n + 1), 1).reweight(1000)
                assert result.ess == 1
                assert result.collapsed == (n > 10)


class TestHydrogenRegression(unittest.TestCase):
    def test_radial_integrals(self):
        for b in (0.8, 1.0, 1.5):
            with self.subTest(b=b):
                assert abs(pin.radial_energy(b) - pin.energy(b)) < 1e-12

    def test_common_draw(self):
        n = 65536
        radii = np.random.Generator(np.random.PCG64(98)).gamma(3.0, 0.5, n)
        sample = HydrogenSample(radii, 1)
        # Five asymptotic standard errors rounded up, or roundoff at b = 1.
        targets = (
            (0.8, 0.00273, 0.823974609375),
            (1, 1e-12, 1),
            (1.5, 0.0241, 0.7023319615912207),
        )
        for b, tolerance, rho in targets:
            with self.subTest(b=b):
                result = sample.reweight(b)
                assert_allclose(result.energy, pin.energy(b), rtol=0, atol=tolerance)
                energy, ess = pin.sample_moments(radii, 1, b)
                assert_allclose(result.energy, energy, rtol=0, atol=1e-12)
                assert_allclose(result.ess / n, ess / n, rtol=0, atol=1e-12)
                if b == 1:
                    assert_allclose(result.ess, n, rtol=0, atol=1e-9)
                else:
                    assert_allclose(result.ess / n, rho, rtol=0, atol=0.02)
                assert not result.collapsed

        collapsed = sample.reweight(100000)
        assert isfinite(collapsed.energy)
        assert_allclose(collapsed.ess, 1, rtol=0, atol=1e-12)
        assert collapsed.collapsed
