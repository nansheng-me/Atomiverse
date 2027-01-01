"""Regression pins from pin.py (Python 3.12.3, exact subset pseudovalues)."""

import unittest
from fractions import Fraction
from itertools import permutations
from math import inf, isclose, nan, nextafter, sqrt
from sys import float_info

import numpy as np
from numpy.testing import assert_raises_regex
from pin import reference
from ratio import ratio_error

X = (2, 4, 5, 9)
Y = (1, 2, 3, 4)


class TestRatioError(unittest.TestCase):
    def test_pairing_changes_error_at_fixed_ratio(self):
        # Exact pin.py records "paired" and "reversed", including sample moments.
        for y, cov, linear, jackknife in (
            (Y, Fraction(11, 3), Fraction(2, 75), Fraction(113, 3136)),
            (Y[::-1], Fraction(-11, 3), Fraction(6, 5), Fraction(564097, 451584)),
        ):
            with self.subTest(y=y):
                pin = reference(X, y)
                assert pin["ratio"] == 2
                assert pin["var_x"] == Fraction(26, 3)
                assert pin["var_y"] == Fraction(5, 3)
                assert pin["cov_xy"] == cov
                assert pin["linear_variance"] == linear
                assert pin["jackknife_variance"] == jackknife
                ratio, error = ratio_error(X, y)
                assert isclose(ratio, 2, rel_tol=1e-12, abs_tol=1e-12)
                assert isclose(error, sqrt(jackknife), rel_tol=1e-12, abs_tol=1e-12)

    def test_proportional_blocks_cancel_only_with_covariance(self):
        x = (2, 4, 6, 8)
        pin = reference(x, Y)
        assert pin["without_covariance"] == Fraction(8, 15)
        assert pin["linear_variance"] == pin["jackknife_variance"] == 0
        assert ratio_error(x, Y) == (2, 0)
        assert ratio_error((1, 2, 3), (10, 20, 30)) == (0.1, 0)

    def test_refuses_full_sample_before_deletions(self):
        for y in ((0, 0, 0), (1, -1, 0), (1, -1, 2**-44), (10**12 + 1, 1 - 10**12, 0)):
            with self.subTest(y=y), assert_raises_regex(ValueError, "full sample"):
                ratio_error((1, 2, 3), y)

    def test_refuses_unsafe_retained_denominator(self):
        for y, index in (
            ((2, 1, -1), 0),
            ((2, 1, -1 + 2**-44), 0),
            ((0, 2, 0), 1),
            ((10**12 + 1, 1 - 10**12, 4), 2),
        ):
            with self.subTest(y=y), assert_raises_regex(ValueError, f"deleted index {index}"):
                ratio_error((1, 2, 3), y)

    def test_exact_cutoff_with_rounded_magnitude(self):
        x = (1, 2, 3, 4)
        y = (10**20, -(10**20), 2_000_100_000_002, -1_999_899_999_998)
        assert 10**12 * abs(sum(y)) == sum(map(abs, y))
        for a, b, sample in (
            (x, y, "full sample"),
            ((1, *x), (4 * 10**20, *y), "deleted index 0"),
        ):
            with self.subTest(sample=sample):
                assert reference(a, b) == {"refuse": sample}
                with assert_raises_regex(ValueError, f"unsafe denominator in {sample}"):
                    ratio_error(a, b)

        # Moving one block up by one representable step clears the cutoff.
        above = (y[0], y[1], nextafter(y[2], inf), y[3])
        assert ratio_error(x, above)[0] == float(reference(x, above)["ratio"])

    def test_translation_preserves_standard_error(self):
        y = (1, 1, 1)
        for shift in (0, 2**52):
            with self.subTest(shift=shift):
                x = (shift, shift, shift + 1)
                pin = reference(x, y)
                assert pin["jackknife_variance"] == Fraction(1, 9)
                ratio, error = ratio_error(x, y)
                assert ratio == float(pin["ratio"])
                assert isclose(error, 1 / 3, rel_tol=1e-12, abs_tol=1e-12)

    def test_resolves_small_retained_sums(self):
        for x, y in (
            ((1, 2, 3), (2, 1, -1 + 2**-36)),
            ((1, 2, 3), (1, 1, -1 + 2**-36 + 2**-53)),
            ((2**60, 3, 5), (2**60, 1, 1)),
        ):
            with self.subTest(x=x, y=y):
                pin = reference(x, y)
                ratio, error = ratio_error(x, y)
                assert isclose(ratio, pin["ratio"], rel_tol=1e-12, abs_tol=1e-12)
                assert isclose(error, sqrt(pin["jackknife_variance"]), rel_tol=1e-12, abs_tol=1e-12)

    def test_two_blocks_with_negative_denominators(self):
        # Retained ratios -1 and -3 give half their absolute difference.
        assert ratio_error((1, 6), (-1, -2)) == (-7 / 3, 1)

    def test_common_scale_preserves_estimate_and_guard(self):
        for scale in (2.0**-700, 2.0**700):
            with self.subTest(scale=scale):
                ratio, error = ratio_error([a * scale for a in X], [b * scale for b in Y])
                assert ratio == 2
                assert isclose(error, sqrt(113 / 3136), rel_tol=1e-12, abs_tol=1e-12)
                with assert_raises_regex(ValueError, "deleted index 0"):
                    ratio_error((scale,) * 3, (2 * scale, scale, (-1 + 2**-44) * scale))

    def test_standard_error_scales_with_numerator(self):
        for scale in (2.0**-700, 2.0**700):
            with self.subTest(scale=scale):
                ratio, error = ratio_error([a * scale for a in X], Y)
                assert ratio / scale == 2
                assert isclose(error / scale, sqrt(113 / 3136), rel_tol=1e-12, abs_tol=1e-12)

    def test_standard_error_at_binary64_limit_in_every_order(self):
        k = 2.0**1020
        x, y = (3 * k, 11 * k, -14 * k), (0.46069467473949965,) * 3
        # The retained ratios are -x_i / (2 y_0) and have zero mean.
        variance = Fraction(326 * int(k) ** 2, 6) / Fraction(y[0]) ** 2
        assert reference(x, y)["jackknife_variance"] == variance
        largest = Fraction(float_info.max)
        midpoint = (largest + Fraction(nextafter(float_info.max, 0))) / 2
        assert midpoint**2 < variance <= largest**2
        for order in permutations(x):
            with self.subTest(order=order):
                assert ratio_error(order, y) == (0.0, float_info.max)

    def test_one_denominator_step_lower_overflows_in_every_order(self):
        k = 2.0**1020
        x, y = (3 * k, 11 * k, -14 * k), (nextafter(0.46069467473949965, 0),) * 3
        # Halfway between the largest float and the next power of two.
        midpoint = (Fraction(float_info.max) + 2**1024) / 2
        assert reference(x, y)["jackknife_variance"] > midpoint**2
        for order in permutations(x):
            with self.subTest(order=order), np.testing.assert_raises(OverflowError):
                ratio_error(order, y)

    def test_rounding_at_the_overflow_midpoint(self):
        # Centered numerators (11, 2, -13) * q give SE = 7q / y_0.
        # Adding one to each makes the inputs exactly representable.
        q = (2**54 - 1) // 7
        x, y = (11 * q + 1, 2 * q + 1, -13 * q + 1), (2.0**-970,) * 3
        midpoint = (Fraction(float_info.max) + 2**1024) / 2
        assert reference(x, y)["jackknife_variance"] == midpoint**2
        with np.testing.assert_raises(OverflowError):
            ratio_error(x, y)

        below = (x[0], x[1] - 1, x[2])
        assert Fraction(float_info.max) ** 2 < reference(below, y)["jackknife_variance"] < midpoint**2
        assert ratio_error(below, y)[1] == float_info.max

    def test_standard_error_outside_binary64_range(self):
        x, y = (float_info.max, -float_info.max, 0), (0.55,) * 3
        assert reference(x, y)["jackknife_variance"] > Fraction(float_info.max) ** 2
        with np.testing.assert_raises(OverflowError):
            ratio_error(x, y)

    def test_pin_preserves_float32_blocks_in_both_columns(self):
        x = np.array([1, 3, 8], dtype=np.float32)
        y = (1, 2, 4)
        expected = reference(x.tolist(), y)
        assert expected["jackknife_variance"] == Fraction(211, 2025)
        assert reference(x, y) == expected

        weights = np.array([0.1, 0.2, 0.4], dtype=np.float32)
        assert reference(x, weights) == reference(x.tolist(), weights.tolist())

    def test_pin_uses_unbounded_integers_for_both_columns(self):
        blocks = np.full(3, 10_000_000, dtype=np.int64)
        expected = reference(blocks.tolist(), blocks.tolist())
        assert expected["ratio"] == 1
        assert expected["jackknife_variance"] == 0
        assert reference(blocks, blocks) == expected
        x = np.array([10**10, -(10**10), 0], dtype=np.int64)
        assert reference(x, (1, 1, 1))["var_x"] == 10**20

    def test_refuses_ratios_outside_float_range(self):
        with assert_raises_regex(ValueError, "nonfinite ratio in full sample"):
            ratio_error((1, 2), (1e-315, 1e-315))
        with assert_raises_regex(ValueError, "nonfinite ratio in deleted index 0"):
            ratio_error((1, 2), (1, 1e-315))

    def test_requires_at_least_two_pairs(self):
        for x, y in (((), ()), ((1,), (2,)), (X, Y[:-1]), (X[:-1], Y)):
            with self.subTest(x=x, y=y), assert_raises_regex(ValueError, "equal lengths"):
                ratio_error(x, y)

    def test_requires_finite_real_blocks(self):
        for bad in (nan, inf, -inf, 2j, "1", None, True):
            for x, y in (((1, bad), (1, 2)), ((1, 2), (1, bad))):
                with self.subTest(x=x, y=y), assert_raises_regex(ValueError, "finite real"):
                    ratio_error(x, y)
