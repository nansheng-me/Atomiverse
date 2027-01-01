"""Restricted MP2 denominator checks against independent scalar references."""

import unittest

import numpy as np
import pin
from denominators import denominators


def check_tensor(actual, expected, rtol):
    np.testing.assert_equal(np.isfinite(actual).all(), True)
    np.testing.assert_array_less(actual, 0.0)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=0, equal_nan=False, strict=True)


class TestDenominators(unittest.TestCase):
    def test_two_level_correlation(self):
        k = float(pin.K)
        for name, eps in pin.TWO_LEVELS.items():
            with self.subTest(case=name):
                d, amplitude, energy = pin.two_level(eps)
                actual = denominators(eps, 1)
                check_tensor(actual, np.full((1, 1, 1, 1), d), 0)
                np.testing.assert_allclose(
                    [k / actual.item(), k**2 / actual.item()],
                    [amplitude, energy],
                    rtol=pin.RTOL,
                    atol=0,
                    equal_nan=False,
                )

    def test_unsorted_near_gap(self):
        eps = pin.ASYMMETRIC
        check_tensor(denominators(eps, 2), pin.reference(eps, 2), 0)

    def test_within_space_degeneracy(self):
        eps = np.array([-1, -1, 2, 2], dtype=np.float32)
        check_tensor(denominators(eps, np.int64(2)), pin.reference(eps, 2), 0)

    def test_smallest_binary64_gap(self):
        eps = (0.0, np.finfo(np.float64).smallest_subnormal)
        check_tensor(denominators(eps, 1), pin.reference(eps, 1), 0)

    def test_silicon(self):
        eps, nocc = pin.silicon()
        np.testing.assert_equal((nocc, len(eps) - nocc), (4, 8))
        check_tensor(denominators(eps, nocc), pin.reference(eps, nocc), pin.RTOL)

    def test_nonpositive_gap(self):
        for name, (eps, nocc) in pin.REJECTED.items():
            with self.subTest(case=name), np.testing.assert_raises_regex(ValueError, "gap"):
                denominators(eps, nocc)

    def test_invalid_partition(self):
        for count in (0, -1, 2, 3, True, 1.0, [1]):
            with self.subTest(count=count), np.testing.assert_raises(ValueError):
                denominators([-1, 1], count)

    def test_invalid_energies(self):
        for eps in ([], [[0, 1]], [0j, 1], ["0", "1"], [np.nan, 1], [-np.inf, 1], [0, np.inf]):
            with self.subTest(eps=eps), np.testing.assert_raises(ValueError):
                denominators(eps, 1)

    def test_masked_energy(self):
        for hidden in (0.5, 8.0):
            eps = np.ma.array([-0.5, hidden], mask=[False, True])
            with self.subTest(hidden=hidden), np.testing.assert_raises_regex(ValueError, "masked"):
                denominators(eps, 1)

    def test_masked_count(self):
        with np.testing.assert_raises_regex(ValueError, "masked"):
            denominators(pin.TWO_LEVELS["unit_gap"], np.ma.array(1, mask=True))

    def test_complete_masked_arrays(self):
        eps = pin.TWO_LEVELS["unit_gap"]
        actual = denominators(np.ma.array(eps, mask=False), np.ma.array(1, mask=False))
        check_tensor(actual, pin.reference(eps, 1), 0)

    def test_overflow(self):
        largest = np.finfo(np.float64).max
        for eps in ([-largest, largest], [0, largest]):
            with self.subTest(eps=eps), np.testing.assert_raises(ValueError):
                denominators(eps, 1)

    def test_clipping_is_detected(self):
        eps = pin.TWO_LEVELS["one_step"]
        expected = pin.reference(eps, 1)
        actual = denominators(eps, 1)
        check_tensor(actual, expected, 0)
        clipped = actual.copy()
        clipped[0, 0, 0, 0] = -1e-8
        with np.testing.assert_raises(AssertionError):
            check_tensor(clipped, expected, 0)
