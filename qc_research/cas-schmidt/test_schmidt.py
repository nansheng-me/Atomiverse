"""Spatial-cut regression pins, analytic limits and deliberately faulty comparisons."""

import unittest
from fractions import Fraction

import numpy as np
from pin import CAPS, STATES, dense_schmidt
from schmidt import schmidt

# Offline pin.py stdout, Python 3.12.3, NumPy 2.6.0, lines 1-9 in order.
# Each entry gives the rank and weights at caps 0, 1, 2, 3, 4 and 20.
PINS = {
    ("determinant", 1): (1, [1, 0, 0, 0, 0, 0]),
    ("pair", 1): (2, [1, 0.5, 0, 0, 0, 0]),
    ("sectors", 1): (3, [1, 0.3571428571428572, 0.07142857142857144, 0, 0, 0]),
    ("sectors", 2): (3, [1, 0.3571428571428572, 0.07142857142857144, 0, 0, 0]),
    ("sectors", 3): (2, [1, 0.07142857142857142, 0, 0, 0, 0]),
    ("complex", 1): (2, [1, 0.3333333333333334, 0, 0, 0, 0]),
    ("complex", 2): (
        3,
        [1, 0.21520282388533998, 0.04761904761904761, 3.798227098303918e-65, 9.232978617785732e-128, 0],
    ),
    ("complex", 3): (2, [1, 0.4761904761904761, 0, 0, 0, 0]),
    ("cutoff", 1): (2, [1, 4.249999999999999e-24, 2.5e-25, 0, 0, 0]),
}


def assert_result(actual, expected):
    rank, weights = actual
    expected_rank, expected_weights = expected
    assert isinstance(rank, int) and rank == expected_rank, "Schmidt rank mismatch"
    assert np.isfinite(weights).all()
    np.testing.assert_allclose(
        weights, expected_weights, atol=1e-12, rtol=0, equal_nan=False, err_msg="discarded weight mismatch"
    )


class TestSchmidt(unittest.TestCase):
    def test_pinned_cuts(self):
        for (name, cut), expected in PINS.items():
            for solve in (dense_schmidt, schmidt):
                with self.subTest(case=name, cut=cut, solve=solve.__name__):
                    actual = solve(STATES[name], cut, CAPS)
                    assert_result(actual, expected)
                    assert np.all(np.diff(actual[1]) <= 0)

    def test_global_cap_order(self):
        # Orthogonal rows and columns give squared singular values (9, 4, 1) / 14.
        state = STATES["sectors"]
        caps = [2, 0, 1, 3, 1, 10**30]
        assert_result(schmidt(state, 2, iter(caps)), (3, [1 / 14, 1, 5 / 14, 0, 5 / 14, 0]))
        assert_result(schmidt(state, 2, []), (3, []))

    def test_product_inside_one_sector(self):
        # The occupied 2 by 2 block is an outer product, (1, 2i) times (1, -3).
        state = {(1, 0, 2, 0): 1, (1, 0, 0, 2): -3, (0, 1, 2, 0): 2j, (0, 1, 0, 2): -6j}
        assert_result(schmidt(state, 2, [0, 1, 2]), (1, [1, 0, 0]))

    def test_mapping_keeps_occupation_amplitude_pairs(self):
        class SortedKeys(dict):
            def __iter__(self):
                return iter(sorted(self.keys()))

        # The second row is three times the first, independent of key order.
        state = SortedKeys({(1, 0, 2, 0): 1, (0, 1, 0, 2): 6, (1, 0, 0, 2): 2, (0, 1, 2, 0): 3})
        assert_result(schmidt(state, 2, [1]), (1, [0]))

    def test_unequal_pair_rescaling(self):
        # Orthogonal configurations with amplitudes 1 and 3 lose 1/(1+9) at cap 1.
        tiny = np.finfo(np.longdouble).smallest_subnormal
        for scale in (1, tiny, tiny * np.clongdouble(1j), 10**20, 10**500, Fraction(1, 4), Fraction(1, 10**500)):
            with self.subTest(scale=scale):
                assert_result(schmidt({(1, 2): scale, (2, 1): 3 * scale}, 1, [1]), (2, [0.1]))

    def test_fraction_with_numpy_integers(self):
        # Each component fits, but the cross products during scaling exceed its integer range.
        for n in (np.int32(50_000), np.int64(5_000_000_000)):
            with self.subTest(n=n):
                state = {(1, 2): Fraction(n, n + 1), (2, 1): Fraction(n - 1, 2 * n + 1)}
                assert_result(schmidt(state, 1, [1]), dense_schmidt(state, 1, [1]))

    def test_large_integer_with_complex_amplitude(self):
        assert_result(schmidt({(1, 2): 10**20, (2, 1): 3e20j}, 1, [1]), (2, [0.1]))

    def test_equal_pair_rescaling(self):
        for scale in (1, 1e308, 1e-300j, complex(1.5e308, 1.5e308), 5e-324j):
            with self.subTest(scale=scale):
                state = {(3, 0): scale, (0, 3): -scale, (1, 2): 0}
                assert_result(schmidt(state, 1, [0, 1, 2]), (2, [1, 0.5, 0]))

    def test_cutoff_preserves_small_tails(self):
        # A rank test alone cannot detect clipping of the smallest squared norm.
        rank, weights = schmidt(STATES["cutoff"], 1, [1, 2])
        assert rank == 2
        np.testing.assert_allclose(weights, [4.25e-24, 2.5e-25], atol=1e-38, rtol=0, equal_nan=False)
        assert_result(schmidt({(1, 2): 1, (2, 1): 1e-12}, 1, [1]), (1, [1e-24]))

    def test_invalid_state(self):
        for state in (
            {},
            {"10": 1},
            {(0, 1): 1, (1,): 2},
            {(4, 0): 1},
            {(-1, 0): 1},
            {(True, 0): 1},
            {(np.timedelta64(1, "D"), 0): 1},
            {(1.0, 0): 1},
            {(1, 0): 1, (0, 2): 1},
            {(1, 0): 0},
            {(1, 0): np.nan},
            {(1, 0): complex(1, np.inf)},
            {(1, 0): [1, 2]},
            {(1, 0): 10**20, (0, 1): None},
            {(1, 0): 10**20, (0, 1): np.inf},
        ):
            with self.subTest(state=state), np.testing.assert_raises(ValueError):
                schmidt(state, 1, [1])

    def test_invalid_cut_and_cap(self):
        for cut in (-1, 0, 2, 3, 1.0, True, np.timedelta64(1, "D")):
            with self.subTest(cut=cut), np.testing.assert_raises(ValueError):
                schmidt(STATES["pair"], cut, [1])
        for cap in (-1, 1.0, False, "2", np.timedelta64(1, "D")):
            with self.subTest(cap=cap), np.testing.assert_raises(ValueError):
                schmidt(STATES["pair"], 1, [0, cap])

    def faulty_per_sector(self):
        # Keeping one value in each sector retains both 9/14 and 4/14.
        rank, weights = schmidt(STATES["sectors"], 2, CAPS)
        weights[CAPS.index(1)] = 1 / 14
        assert_result((rank, weights), PINS["sectors", 2])

    def test_rejects_per_sector_cap(self):
        with np.testing.assert_raises_regex(AssertionError, "discarded weight mismatch"):
            self.faulty_per_sector()

    def test_rejects_corrupt_rank(self):
        rank, weights = schmidt(STATES["sectors"], 2, CAPS)
        with np.testing.assert_raises_regex(AssertionError, "Schmidt rank mismatch"):
            assert_result((rank - 1, weights), PINS["sectors", 2])
