"""Regression checks for the finite-window line area."""

import unittest

import numpy as np
from line_area import line_area
from numpy.testing import assert_allclose, assert_raises
from pin import ATOL, RTOL, integrate, pins

PROFILES = ("gaussian", "lorentzian")


class TestLineArea(unittest.TestCase):
    def test_quadrature(self):
        for record in pins():
            inputs = record["inputs"]
            with self.subTest(**inputs):
                actual = line_area(**inputs)
                assert_allclose(actual, record["reference"], atol=record["atol"], rtol=record["rtol"])

    def test_numpy_scalar_parameters(self):
        for profile in PROFILES:
            reference, _ = integrate(profile, 3, 0.5, 2, 2.5, 3.5)
            for parameter in ("center", "width", "strength"):
                for dtype in (np.float64, np.longdouble):
                    with self.subTest(profile=profile, parameter=parameter, dtype=dtype):
                        params = {"center": 3, "width": 0.5, "strength": 2}
                        params[parameter] = dtype(params[parameter])
                        area = line_area(profile, **params, lower=2.5, upper=3.5)
                        assert type(area) is float
                        assert_allclose(area, reference, atol=ATOL, rtol=RTOL)
                        batch = line_area(profile, **params, lower=[2.5], upper=[3.5])
                        assert batch.dtype == np.float64
                        assert_allclose(batch, [reference], atol=ATOL, rtol=RTOL)

    def test_doubled_width_fails_centered_pin(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                reference, _ = integrate(profile, 3, 0.5, 2, 2.5, 3.5)
                actual = line_area(profile, 3, 0.5, 2, 2.5, 3.5)
                assert_allclose(actual, reference, atol=ATOL, rtol=RTOL)
                wrong = line_area(profile, 3, 1.0, 2, 2.5, 3.5)
                with assert_raises(AssertionError):
                    assert_allclose(wrong, reference, atol=ATOL, rtol=RTOL)

    def test_lorentzian_half_strength(self):
        # atan(1) - atan(-1) = pi/2.
        assert_allclose(line_area("lorentzian", 3, 0.5, np.uint64(2), 2.5, 3.5), 1, atol=ATOL, rtol=RTOL)

    def test_adjacent_windows(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                edges = np.array([2.5, 2.75, 3, 3.5, 4])
                parts = line_area(profile, 3, 0.5, 2, edges[:-1], edges[1:])
                total = line_area(profile, 3, 0.5, 2, edges[0], edges[-1])
                assert_allclose(parts.sum(), total, atol=ATOL, rtol=RTOL)

    def test_broadcast_windows(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                lower, upper = [3, 2.75], [3.5, 4]
                actual = line_area(profile, 3, 0.5, 2, np.array(lower)[:, None], upper)
                expected = [[integrate(profile, 3, 0.5, 2, a, b)[0] for b in upper] for a in lower]
                assert_allclose(actual, expected, atol=ATOL, rtol=RTOL)

    def test_right_tail(self):
        # Both Gaussian CDF values round to one here. A zero result must fail.
        reference, _ = integrate("gaussian", 0, 1, 1, 9, 10)
        assert_allclose(line_area("gaussian", 0, 1, 1, 9, 10), reference, atol=0, rtol=RTOL)

    def test_coordinate_scale(self):
        # Reflection and a common change of units preserve the area from 1 to 2 widths.
        scale = 1e308
        for profile in PROFILES:
            reference, _ = integrate(profile, 0, 1, 1, 1, 2)
            for center, lower, upper in ((-scale, 0, scale), (scale, -scale, 0)):
                with self.subTest(profile=profile, center=center), np.errstate(over="raise"):
                    actual = line_area(profile, center, scale, 1, lower, upper)
                    assert_allclose(actual, reference, atol=ATOL, rtol=RTOL)

    def test_empty_windows(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                empty = line_area(profile, 0, 1, 1, np.empty((0, 1)), [1, 2])
                assert empty.shape == (0, 2)
            for lower, upper in ((np.nan, []), ([], np.inf)):
                with self.subTest(profile=profile, lower=lower, upper=upper), assert_raises(ValueError):
                    line_area(profile, 0, 1, 1, lower, upper)

    def test_zero_length(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                assert line_area(profile, 3, 0.5, 2, 3.25, 3.25) == 0

    def test_invalid_input(self):
        with assert_raises(ValueError):
            line_area("unknown", 3, 0.5, 2, 2.5, 3.5)
        for profile in PROFILES:
            with self.subTest(profile=profile):
                with assert_raises(ValueError):
                    line_area(profile, 3, 0.5, 2, [2, 4], 3)
                for width in (0, -0.5):
                    with assert_raises(ValueError):
                        line_area(profile, 3, width, 2, 2.5, 3.5)
                for index in range(5):
                    for bad in (np.nan, np.inf, -np.inf):
                        args = [3, 0.5, 2, 2.5, 3.5]
                        args[index] = bad
                        with assert_raises(ValueError):
                            line_area(profile, *args)
