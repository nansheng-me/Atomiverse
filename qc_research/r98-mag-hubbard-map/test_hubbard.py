"""CPU validation against a spin-resolved dense Hubbard dimer."""

import math
import sys
import unittest

import numpy as np
from hubbard import exchange
from numpy.testing import assert_allclose, assert_raises
from pin import RATIOS, spin_sectors

GAP_ATOL = 1e-12
ERROR_ATOL = 1e-11


class HubbardTest(unittest.TestCase):
    def test_dense_gap_and_fractional_error(self):
        matrices, triplet = spin_sectors(RATIOS)
        gaps = triplet - np.linalg.eigvalsh(matrices)[:, 0]
        assert len(gaps) == 12
        for x, gap in zip(RATIOS, gaps, strict=True):
            with self.subTest(x=x):
                result = exchange(float(x))
                assert_allclose(result.gap, gap, rtol=0, atol=GAP_ATOL)
                if x > 0:
                    assert result.superexchange == 4 / x
                    assert_allclose(result.fractional_error, 4 / x / gap - 1, rtol=0, atol=ERROR_ATOL)

    def test_triplet_spin_partner(self):
        matrices, triplet = spin_sectors(RATIOS)
        assert triplet == 0
        partner = np.array([0.0, 1.0, -1.0, 0.0]) / math.sqrt(2)
        assert_allclose(matrices @ partner, 0, rtol=0, atol=1e-12)

    def test_noninteracting_limit(self):
        result = exchange(0)
        assert result.gap == 2
        assert result.superexchange is None
        assert result.fractional_error is None

    def test_positive_decreasing_gap_and_overestimate(self):
        previous = exchange(0)
        previous_error = math.inf
        for x in RATIOS[1:]:
            result = exchange(float(x))
            assert 0 < result.gap < previous.gap
            assert 0 < result.fractional_error < previous_error
            previous = result
            previous_error = result.fractional_error

    def test_five_percent_crossing(self):
        assert exchange(8).fractional_error > 0.05
        assert exchange(9).fractional_error < 0.05
        crossing = 2 / math.sqrt(0.05 * 1.05)
        assert_allclose(exchange(crossing).fractional_error, 0.05, rtol=0, atol=ERROR_ATOL)

    def test_reject_superexchange_as_exact(self):
        # NumPy 2.6.0, pin.py, gap/t column at U/t = 1 and 64.
        at_one = exchange(1)
        gap_at_one = 1.56155281280883
        assert_allclose(at_one.gap, gap_at_one, rtol=0, atol=GAP_ATOL)
        with assert_raises(AssertionError):
            assert_allclose(at_one.superexchange, gap_at_one, rtol=0, atol=GAP_ATOL)
        assert_allclose(exchange(64).gap, 0.062439083762811265, rtol=0, atol=GAP_ATOL)

    def test_strong_coupling_precision(self):
        # At x = 1e10 the corrections to the leading terms are below one ulp.
        assert math.isclose(exchange(1e10).fractional_error, 4e-20, rel_tol=1e-15)
        assert exchange(sys.float_info.max).gap == 4 / sys.float_info.max

    def test_reject_unphysical_ratios(self):
        for x in (-1, math.inf, -math.inf, math.nan):
            with self.subTest(x=x), assert_raises(ValueError):
                exchange(x)
