"""Exercise exceptional energy terms through the actual occupied-tile transform."""

import unittest
from math import ldexp

import numpy as np
from tile import simulate


class RangeTests(unittest.TestCase):
    def test_opposite_spin(self):
        c = np.stack([np.eye(2)] * 2)
        for exponent in (-550, 520, -1022, 1023):
            value = ldexp(1.0, exponent)
            eri = np.full((2,) * 4, value)
            eps = np.array([[0.0, value / 2]] * 2)
            result = simulate(eri, c, eps, (1, 1), 10000, 20000, lambda _: 0)
            assert result.energies[-1] == -value

    def test_same_spin(self):
        c = np.stack([np.eye(4)] * 2)
        for exponent in (-550, 520, 1023):
            value = ldexp(1.0, exponent)
            eri = np.zeros((4,) * 4)
            for i, a in [(0, 2), (2, 0)]:
                for j, b in [(1, 3), (3, 1)]:
                    eri[i, a, j, b] = eri[j, b, i, a] = value
            eps = np.array([[0.0, 0.0, value / 2, value / 2]] * 2)
            result = simulate(eri, c, eps, (2, 0), 10000, 20000, lambda _: 0)
            assert result.energies[-1] == -value

    def test_gap_overflow_and_true_result_overflow(self):
        c = np.stack([np.eye(2)] * 2)
        value = ldexp(1.0, 1023)
        eri = np.full((2,) * 4, value)
        eps = np.array([[-value, value]] * 2)
        result = simulate(eri, c, eps, (1, 1), 10000, 20000, lambda _: 0)
        assert result.energies[-1] == -value / 4
        with np.testing.assert_raises(FloatingPointError):
            simulate(eri, c, eps / value, (1, 1), 10000, 20000, lambda _: 0)
