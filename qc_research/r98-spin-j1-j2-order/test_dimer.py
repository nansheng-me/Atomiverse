"""Finite-ring regression against the standalone dense calculation in pin.py."""

import unittest
from fractions import Fraction
from functools import reduce

import numpy as np
import pin
from dimer import dimer_order
from numpy.testing import assert_allclose, assert_array_less, assert_equal, assert_raises_regex

# Offline pin.py JSON, NumPy 2.6.0. Separations run from zero through n - 1.
GAPS = {6: 0.49999999999999933, 8: 0.4045169625395708}
PINS = {
    6: {
        "bond_mean": -0.35000000000000014,
        "correlation": [
            0.24,
            -0.1350000000000002,
            0.14000000000000007,
            -0.1600000000000002,
            0.14000000000000007,
            -0.13500000000000023,
        ],
        "dimer_mean": 1.3877787807814457e-16,
        "variance": 0.15833333333333344,
        "projected_variance": 0.15000000000000024,
    },
    8: {
        "bond_mean": -0.36904761904761846,
        "correlation": [
            0.2358276643990932,
            -0.139172335600907,
            0.1405895691609978,
            -0.14512471655328799,
            0.14058956916099777,
            -0.145124716553288,
            0.1405895691609978,
            -0.13917233560090697,
        ],
        "dimer_mean": 3.608224830031759e-16,
        "variance": 0.15327380952380953,
        "projected_variance": 0.1428571428571429,
    },
}


class DimerOrderTests(unittest.TestCase):
    def test_ring_size(self):
        for n in (4, 7):
            with self.subTest(n=n), assert_raises_regex(ValueError, "even ring"):
                dimer_order(n)

    def test_full_bond_trace(self):
        for n, expected in PINS.items():
            with self.subTest(n=n):
                order = dimer_order(n)
                assert_allclose(float(order.bond_mean), expected["bond_mean"], rtol=0, atol=1e-12)
                assert_allclose(np.array(order.correlation, dtype=float), expected["correlation"], rtol=0, atol=1e-12)
                assert_allclose(float(order.dimer_mean), expected["dimer_mean"], rtol=0, atol=1e-12)
                assert_allclose(float(order.variance), expected["variance"], rtol=0, atol=1e-12)

    def test_staggered_sum(self):
        for n in PINS:
            with self.subTest(n=n):
                order = dimer_order(n)
                staggered = sum((-1) ** r * c for r, c in enumerate(order.correlation)) / n
                t = Fraction(1, 2 ** (n - 2))
                closed = (Fraction(9, 64) + Fraction(3, 32 * n) - Fraction(3, 4 * n) * t) / (1 - t)
                assert_equal(staggered, closed)
                assert_equal(order.variance, closed)
                assert_equal(order.dimer_mean, 0)


class GroundProjectorTests(unittest.TestCase):
    def test_rotated_ensemble_and_negative_controls(self):
        rotation = np.array([[3, -4], [4, 3]]) / 5
        singlet = np.array([0, 1, -1, 0]) / np.sqrt(2)
        for n, expected in PINS.items():
            with self.subTest(n=n):
                levels, q, d = pin.ground_space(n)
                assert_allclose(levels[2] - levels[0], GAPS[n], rtol=0, atol=1e-12)
                full = pin.measure(n, q, d)
                for key, value in expected.items():
                    assert_allclose(full[key], value, rtol=0, atol=1e-12)
                for basis in (q @ rotation, q * [1, 1j]):
                    transformed = pin.measure(n, basis, d)
                    for key in expected:
                        assert_allclose(transformed[key], full[key], rtol=0, atol=1e-12)

                staggered = sum((-1) ** r * c for r, c in enumerate(full["correlation"])) / n
                assert_allclose(staggered, full["variance"], rtol=0, atol=1e-12)
                assert_array_less(1e-3, full["variance"] - full["projected_variance"])

                covering = reduce(np.kron, [singlet] * (n // 2))
                assert_allclose(q @ (q.T @ covering), covering, rtol=0, atol=1e-12)
                assert_allclose(covering @ d @ covering, -3 / 8, rtol=0, atol=1e-12)
                assert_allclose(full["dimer_mean"], 0, rtol=0, atol=1e-12)
