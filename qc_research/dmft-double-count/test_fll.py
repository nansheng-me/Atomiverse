"""CPU checks against the independent unordered-pair energy."""

import unittest
from fractions import Fraction
from itertools import product
from math import nextafter, ulp
from sys import float_info

import numpy as np
from fll import fll_shifts
from pin_fll import ATOL_EV, cases, pair_slopes


def assert_shifts(actual, exact):
    """Require two finite binary64 components in the reference spin order."""
    observed = np.asarray(actual)
    expected = np.asarray(exact, dtype=np.float64)
    assert observed.shape == (2,)
    assert np.isfinite(observed).all()
    np.testing.assert_allclose(observed, expected, strict=True, atol=ATOL_EV, rtol=0, equal_nan=False)


def polarized_case():
    """Verify the unmodified pair before testing a loss of spin resolution."""
    exact = pair_slopes(4, 1, Fraction("4"), Fraction("0.8"))
    actual = fll_shifts(4, 1, 4.0, 0.8)
    assert_shifts(actual, exact)
    mean = sum(actual) / 2
    return (mean, mean), exact


class TestFLL(unittest.TestCase):
    def test_integer_shell_regression(self):
        seen = set()
        for inputs, exact in cases():
            with self.subTest(inputs=inputs):
                assert inputs not in seen
                seen.add(inputs)
                assert_shifts(fll_shifts(*inputs), exact)
        interactions = {(0, 0), (4, 0), (4, 0.8), (5, 1.8)}
        assert seen == {(a, b, u, j) for a, b in product(range(6), repeat=2) for u, j in interactions}

    def test_cancellation_of_finite_products(self):
        # The two products round to the same float even though U-J or 3U-J is 1 eV.
        for a, b, u, j in ((5, 0, 2**53 - 1, 2**53 - 2), (2, 3, (2**53 - 2) // 3, 2**53 - 3)):
            for up, down in ((a, b), (b, a)):
                with self.subTest(up=up, down=down):
                    exact = pair_slopes(up, down, Fraction(u), Fraction(j))
                    assert_shifts(fll_shifts(up, down, float(u), float(j)), exact)

    def test_finite_shifts_after_intermediate_overflow(self):
        # Overflow in the Coulomb term, exchange term, or both.
        for u, j in ((2.0**1022, 2.0**1021), (2.0**1021, 2.0**1023), (2.0**1022, 2.0**1023)):
            for a, b in ((3, 2), (2, 3)):
                with self.subTest(up=a, down=b, u=u, j=j):
                    exact = pair_slopes(a, b, Fraction(u), Fraction(j))
                    assert_shifts(fll_shifts(a, b, u, j), exact)

    def test_only_one_shift_out_of_range(self):
        for sign in (-1, 1):
            u, j = sign * 2.0**1022, sign * 2.0**1020
            up, down = fll_shifts(3, 2, u, j)
            exact_up, exact_down = pair_slopes(3, 2, Fraction(u), Fraction(j))
            assert up == float(exact_up)
            assert sign * exact_down > np.finfo(float).max
            assert down == sign * np.inf

    def test_rounding_at_overflow_boundary(self):
        u, j = 6.949383080422341e307, 1.2069472951346128e307
        tie = nextafter(j, 0.0)
        for exchange, steps in ((nextafter(tie, 0.0), 7), (tie, 8), (j, 9)):
            limit = float_info.max if steps < 8 else np.inf
            for sign, (a, b) in product((-1, 1), ((0, 3), (3, 0))):
                with self.subTest(up=a, down=b, sign=sign, exchange=exchange):
                    exact = pair_slopes(a, b, Fraction(sign * u), Fraction(sign * exchange))
                    actual = fll_shifts(a, b, sign * u, sign * exchange)
                    empty = 0 if a == 0 else 1
                    excess = abs(exact[empty]) - Fraction(float_info.max)
                    assert excess == Fraction(steps, 16) * Fraction(ulp(float_info.max))
                    assert actual[empty] == sign * limit
                    assert actual[1 - empty] == float(exact[1 - empty])

    def test_spin_exchange_and_splitting(self):
        for a, b in product(range(8), repeat=2):
            with self.subTest(up=a, down=b):
                up, down = fll_shifts(a, b, 6.5, 0.9)
                assert_shifts(fll_shifts(b, a, 6.5, 0.9), (down, up))
                np.testing.assert_allclose(up - down, -0.9 * (a - b), atol=ATOL_EV, rtol=0, equal_nan=False)

    def test_zero_exchange_degeneracy(self):
        up, down = fll_shifts(5, 0, 4.0, 0.0)
        assert up == down

    def test_spin_average_fails(self):
        corrupted, exact = polarized_case()
        with np.testing.assert_raises(AssertionError):
            assert_shifts(corrupted, exact)

    def test_integer_scalar_conversion(self):
        actual = fll_shifts(np.uint8(0), np.uint8(5), np.float32(4), np.float32(1))
        assert_shifts(actual, pair_slopes(0, 5, Fraction(4), Fraction(1)))

    def test_invalid_counts(self):
        for bad in (True, False, np.bool_(True), 1.0, 0.25, "1", None):
            for counts in ((bad, 1), (1, bad)):
                with self.subTest(counts=counts), np.testing.assert_raises(TypeError):
                    fll_shifts(*counts, 4, 1)
        for counts in ((-1, 1), (1, -1)):
            with self.subTest(counts=counts), np.testing.assert_raises(ValueError):
                fll_shifts(*counts, 4, 1)

    def test_nonfinite_interactions(self):
        for bad in (np.nan, np.inf, -np.inf):
            for interactions in ((bad, 0.8), (4, bad)):
                with self.subTest(interactions=interactions), np.testing.assert_raises(ValueError):
                    fll_shifts(4, 1, *interactions)

    def test_nonreal_interactions(self):
        for interactions in ((4j, 0), (4, "0.8")):
            with self.subTest(interactions=interactions), np.testing.assert_raises(TypeError):
                fll_shifts(4, 1, *interactions)
