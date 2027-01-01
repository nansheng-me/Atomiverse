"""Hydrogen exponent derivatives against the analytic radial integral in pin.py."""

import math
import unittest

import numpy as np
from vmc import estimate, sample_radii


class VmcForceTest(unittest.TestCase):
    def test_two_blocks(self):
        # The two pairwise products of differences give g = 1/8 and 1/3.
        mean, se = estimate(1.25, np.array([1, 2, 1, 3]), 2)
        assert abs(mean - 11 / 48) <= 1e-13
        assert abs(se - 5 / 48) <= 1e-13

    def test_radial_scale_invariance(self):
        # For pairs (1, 2) and (3, 4), g = 1/8 and 1/48 at every scale.
        for scale in (1.0, 1e-18, 1e18):
            with self.subTest(scale=scale):
                radii = scale * np.arange(1.0, 5.0)
                radii.setflags(write=False)
                np.testing.assert_allclose(estimate(1.25, radii, 2), [7 / 96, 5 / 96], rtol=0, atol=1e-15)

    def test_masked_or_complex_radii(self):
        for radii in (
            np.ma.array([1, 2, 3, 4], mask=[False, False, False, True]),
            np.array([1, 2, 3, 4], dtype=complex),
            np.array([1, 2, 3, complex(4, math.nan)]),
            np.array([1, 2, 3, np.complex128(4 + 4j)], dtype=object),
        ):
            with self.subTest(radii=radii), np.testing.assert_raises(ValueError):
                estimate(1.25, radii, 2)

    def test_invalid_inputs(self):
        for bad in (0, -1, math.inf, -math.inf, math.nan):
            with self.subTest(bad=bad):
                with np.testing.assert_raises(ValueError):
                    sample_radii(bad, 4, 9801)
                with np.testing.assert_raises(ValueError):
                    estimate(bad, np.ones(4), 2)
                with np.testing.assert_raises(ValueError):
                    estimate(1.25, np.array([1, 2, 1, bad]), 2)
        for count, size in ((4, 0), (4, 1), (5, 2), (2, 2), (0, 2)):
            with self.subTest(count=count, size=size), np.testing.assert_raises(ValueError):
                estimate(1.25, np.ones(count), size)
        with np.testing.assert_raises(ValueError):
            estimate(1.25, np.ones((2, 2)), 2)

    def test_stationary_state(self):
        radii = sample_radii(1.0, 131072, 9802)
        for size in (512, 1024):
            mean, se = estimate(1.0, radii, size)
            assert abs(mean) <= 1e-13
            assert 0 <= se <= 1e-13

    def test_off_optimum(self):
        # Independent analytic pins from T = a**2/2 and V = -a.
        for a, seed, pin in ((0.75, 9801, -0.25), (1.25, 9803, 0.25)):
            with self.subTest(a=a):
                radii = sample_radii(a, 131072, seed)
                # The covariance alone cannot detect a uniform rescaling of r.
                radial_se = math.sqrt(3 / radii.size) / (2 * a)
                assert abs(radii.mean() - 1.5 / a) <= 5 * radial_se

                mean, se = estimate(a, radii, 512)
                other, other_se = estimate(a, radii, 1024)
                error = abs(mean - pin)
                assert 0 < se < math.inf
                assert error <= 0.009
                assert error <= 5 * se
                assert 0.5 * se <= other_se <= 2 * se
                assert abs(other - pin) <= min(0.009, 5 * other_se)

                # Omitting the prefactor leaves the same samples' bare covariance.
                assert abs(mean / 2 - pin) > 0.009
