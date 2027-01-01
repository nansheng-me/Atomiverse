"""Check absolute normalization separately from the symmetric splitting error."""

import math
import unittest
from itertools import pairwise

import numpy as np
from dqmc import partition
from numpy.testing import assert_allclose, assert_raises
from pin import traces


class DimerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = (1, 2, 4, 8)
        cls.exact, cls.analytic, cls.split = traces(1, 2, 1, cls.grid)
        cls.results = {n: partition(1, 2, 1, n) for n in cls.grid}

    def test_exact_spectrum(self):
        assert_allclose(self.exact, self.analytic, rtol=0, atol=1e-12)

    def test_free_split_trace_at_large_hopping(self):
        _, analytic, split = traces(22, 0, 1, (3,))
        assert_allclose(split[3], analytic, rtol=1e-13, atol=0)

    def test_field_sum_matches_split_trace(self):
        for n, count in zip(self.grid, (4, 16, 256, 65536), strict=True):
            with self.subTest(slices=n):
                value, visited = self.results[n]
                assert visited == count
                assert_allclose(value, self.split[n], rtol=0, atol=1e-10)

    def test_strong_repulsion_matches_split_trace(self):
        _, _, split = traces(1, 80, 1, (1, 4))
        for n, reference in split.items():
            with self.subTest(slices=n):
                value, _ = partition(1, 80, 1, n)
                assert_allclose(value, reference, rtol=1e-14, atol=0)

    def test_unrepresentable_partition_sum(self):
        with assert_raises(FloatingPointError):
            partition(1, 2000, 1, 1)

    def test_missing_interaction_prefactor_fails(self):
        # Omitting exp(-delta U/4) at both sites multiplies Z by exp(beta U/2).
        value, _ = self.results[4]
        with assert_raises(AssertionError):
            assert_allclose(value * math.exp(1), self.split[4], rtol=0, atol=1e-10)

    def test_second_order_convergence(self):
        bias = [abs(self.results[n][0] - self.exact) for n in self.grid]
        for coarse, fine in pairwise(bias):
            assert fine < coarse
        ratio = bias[-2] / bias[-1]
        assert 3.8 < ratio < 4.1
        assert bias[-1] / self.exact < 0.0015

    def test_commuting_limits(self):
        for t, u in [(1, 0), (0, 2)]:
            with self.subTest(t=t, u=u):
                exact, analytic, _ = traces(t, u, 1, ())
                assert_allclose(exact, analytic, rtol=0, atol=1e-12)
                value, _ = partition(t, u, 1, 4)
                assert_allclose(value, exact, rtol=0, atol=1e-10)

    def test_single_precision_inputs_use_double_precision_arithmetic(self):
        exact, analytic, split = traces(1, 2, 1, (3,))
        args = np.array([1, 2, 1], dtype=np.float32)
        value, _ = partition(*args, 3)
        assert_allclose(value, split[3], rtol=0, atol=1e-10)
        low_exact, low_analytic, low_split = traces(*args, (3,))
        assert_allclose([low_exact, low_analytic, low_split[3]], [exact, analytic, split[3]], rtol=0, atol=1e-12)

    def test_invalid_parameters(self):
        for args in [(math.nan, 2, 1, 1), (1, -1, 1, 1), (1, 2, 0, 1), (1, 2, 1, 0), (1, 2, 1, 32)]:
            with self.subTest(args=args), assert_raises(ValueError):
                partition(*args)
