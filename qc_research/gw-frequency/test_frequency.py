"""Regression and negative control for the Γ two-level GW pole model."""

import unittest
from fractions import Fraction
from functools import partial

import numpy as np
from frequency import sigma_c
from pin import exact_sigma_c

# qc_research/fixtures/gw/test_gw.py, two_levels and TestGW.test_two_levels.
MODEL = {
    "energies": [-0.5, 0.5],
    "nocc": 1,
    "couplings": [[1 / 8, 5 / 16], [5 / 16, -1 / 4]],
    "probe": 1 / 8,
    "gap": 1.0,
    "pole": 1.5,
}
# Offline rational pole sum from pin.py, independent of the quadrature.
PIN = (Fraction(-73, 1224), Fraction(103, 6120))
check_pin = partial(np.testing.assert_allclose, desired=np.array(PIN, dtype=float), rtol=0, atol=1e-12, equal_nan=False)


class TestFrequency(unittest.TestCase):
    def test_exact_pole_sum(self):
        assert exact_sigma_c() == PIN

    def test_in_gap_quadrature(self):
        for order, scale in ((32, 0.5), (64, 0.5), (64, 1.0)):
            with self.subTest(order=order, scale=scale):
                check_pin(sigma_c(**MODEL, order=order, scale=scale))

    def test_one_node_fails_same_tolerance(self):
        coarse = sigma_c(**MODEL, order=1, scale=0.5)
        assert np.isfinite(coarse).all()
        assert abs(coarse[0] - float(PIN[0])) > 1e-3
        with np.testing.assert_raises(AssertionError):
            check_pin(coarse)

    def test_zero_coupling(self):
        result = sigma_c(**(MODEL | {"couplings": np.zeros((2, 2))}))
        np.testing.assert_array_equal(result, [0.0, 0.0])

    def test_single_target_multiple_occupied_levels(self):
        # Real-axis sum at E=0 is (4/3)(1/4 + 4/5 - 9/4) Ha.
        result = sigma_c([-1, -2, 1], 2, [[1, 2, 3]], 0, gap=2, pole=3)
        np.testing.assert_allclose(result, [-8 / 5], rtol=0, atol=1e-12, equal_nan=False)

    def test_invalid_inputs(self):
        for name, values in {
            "probe": (-0.5, 0.5, -1, 1, np.nan, [0]),
            "scale": (0, -1, np.inf),
            "gap": (0, -1, np.nan),
            "pole": (0, -1, np.inf),
            "order": (0, -1, 2.5, True),
            "nocc": (0, 2, 1.5, True),
            "energies": ([[0, 1]], [-np.inf, 1], [0.5, -0.5]),
            "couplings": ([1, 2], [[1]], np.empty((0, 2)), [[1, np.nan]], np.array([[1, 1j]])),
        }.items():
            for value in values:
                with self.subTest(name=name, value=value), np.testing.assert_raises(ValueError):
                    sigma_c(**(MODEL | {name: value}))
