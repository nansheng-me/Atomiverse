"""Compare the projected pair to an independent dense spectrum and test shift laws."""

import math
import unittest

import numpy as np
from pair import solve
from pin import ATOL, BASE, CASES, COUPLINGS, OFFSETS, dense_reference


def assert_unchanged_correlation(original, shifted):
    np.testing.assert_allclose(shifted.correlation, original.correlation, atol=ATOL, rtol=0, equal_nan=False)


class TestPair(unittest.TestCase):
    def test_dense_ground_state_and_residual(self):
        pins = dense_reference(CASES)
        assert np.isfinite(pins).all()
        for case, pin in zip(CASES, pins, strict=True):
            hi, ha, ui, ua, g, s = case
            with self.subTest(ha=ha, g=g, offset=s):
                result = solve(hi, ha, ui + s, ua + s, g)
                assert all(map(math.isfinite, result))
                np.testing.assert_allclose(result, pin, atol=ATOL, rtol=0, equal_nan=False)
                a, b = 2 * hi + ui, 2 * ha + ua
                ground = (a + b) / 2 + s - math.hypot((b - a) / 2, g)
                assert abs(pin[1] - ground) <= ATOL
                residual = g + (b - a) * result.t - g * result.t**2
                assert abs(residual) <= ATOL
                if g != 0:
                    assert result.correlation < -ATOL
                else:
                    assert result.t == result.correlation == 0

    def test_weak_transfer_retains_correlation(self):
        # At this coupling the leading term -g²/(B-A) is smaller than one ulp of A.
        g = 2.0**-30
        result = solve(*BASE, g)
        hi, ha, ui, ua = BASE
        leading = -(g**2) / ((2 * ha + ua) - (2 * hi + ui))
        assert abs(result.correlation - leading) <= math.ulp(leading)

    def test_nonfinite_inputs(self):
        for index in range(5):
            for value in (math.inf, -math.inf, math.nan):
                inputs = [*BASE, COUPLINGS[0]]
                inputs[index] = value
                with self.subTest(index=index, value=value), np.testing.assert_raises_regex(ValueError, "finite"):
                    solve(*inputs)

    def test_overflow(self):
        with np.testing.assert_raises_regex(ValueError, "diagonal gap"):
            solve(-1e308, 1e308, 0.0, 0.0, 0.0)
        with np.testing.assert_raises_regex(ValueError, "diagonal gap"):
            solve(0.0, 0.0, -1e308, 1e308, 0.0)
        with np.testing.assert_raises_regex(ValueError, "denominator"):
            solve(0.0, 6e307, 0.0, 0.0, 1.5e308)
        with np.testing.assert_raises_regex(ValueError, "energy"):
            solve(1e308, 1e308, 0.0, 1.0, 0.0)

    def test_nonpositive_gap(self):
        for ua in (0.0, -1.0):
            with self.subTest(ua=ua), np.testing.assert_raises_regex(ValueError, "positive diagonal gap"):
                solve(0.0, 0.0, 0.0, ua, COUPLINGS[0])


class TestInteractionOffset(unittest.TestCase):
    def test_common_shift(self):
        hi, ha, ui, ua = BASE
        for g in COUPLINGS:
            original = solve(*BASE, g)
            for s in OFFSETS:
                with self.subTest(g=g, offset=s):
                    shifted = solve(hi, ha, ui + s, ua + s, g)
                    assert_unchanged_correlation(original, shifted)
                    assert abs(shifted.t - original.t) <= ATOL
                    assert abs((shifted.reference - original.reference) - s) <= ATOL
                    assert abs((shifted.total - original.total) - s) <= ATOL

    def test_one_sided_shift_breaks_invariance(self):
        hi, ha, ui, ua = BASE
        g = COUPLINGS[0]
        original = solve(*BASE, g)
        faulty = solve(hi, ha, ui, ua + 0.5, g)
        assert abs(faulty.correlation - original.correlation) > 1e-6
        with np.testing.assert_raises(AssertionError):
            assert_unchanged_correlation(original, faulty)
