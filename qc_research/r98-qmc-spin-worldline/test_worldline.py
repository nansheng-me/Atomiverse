"""Scalar enumeration, sampler regressions and the symmetric-split continuum limit."""

import unittest
from itertools import product
from math import cosh, exp, fsum, sinh, sqrt, tanh

import numpy as np
import pin
from worldline import kink_counts, sample


class WorldlineTests(unittest.TestCase):
    def test_periodic_counts(self):
        # Both spins change together at the first and last links of the first path.
        spins = np.array([[[1, -1, -1, -1], [-1, 1, 1, 1]], [[1, 1, 1, 1], [1, -1, 1, -1]]])
        counts = kink_counts(spins)
        np.testing.assert_array_equal(counts, [[2, 2], [0, 4]])
        assert np.all(counts % 2 == 0)

    def test_enumeration_and_missing_closure(self):
        m = 4
        delta = 1.25 / m
        x = delta * 0.8
        states = list(product((-1, 1), repeat=2))
        weights, counts, open_counts = [], [], []
        for path in product(states, repeat=m):
            weight = 1.0
            changes = []
            for i, (a, b) in enumerate(path):
                prev_a, prev_b = path[i - 1]
                weight *= exp(delta * 0.7 * a * b)
                weight *= sinh(x) if prev_a != a else cosh(x)
                weight *= sinh(x) if prev_b != b else cosh(x)
                changes.append((prev_a != a) + (prev_b != b))
            weights.append(weight)
            counts.append(sum(changes))
            open_counts.append(sum(changes[1:]))

        assert len(weights) == 256
        z = fsum(weights)
        mean = np.average(counts, weights=weights)
        centered = np.asarray(counts) - mean
        variance = np.average(centered**2, weights=weights)
        fourth = np.average(centered**4, weights=weights)
        ref = pin.finite(m)
        np.testing.assert_allclose([z, variance, fourth], [ref["Z"], ref["variance"], ref["C4"]], atol=1e-12, rtol=0)
        np.testing.assert_allclose(mean, ref["mean"], atol=1e-12, rtol=0)
        wrong = np.average(open_counts, weights=weights)
        assert abs(wrong - ref["mean"]) > 0.2
        with np.testing.assert_raises(AssertionError):
            np.testing.assert_allclose(wrong, ref["mean"], atol=1e-12, rtol=0)

    def test_zero_field(self):
        ref = pin.finite(8, gamma=0)
        np.testing.assert_allclose(ref["Z"], 4 * cosh(1.25 * 0.7), atol=1e-12, rtol=0)
        assert all(ref[key] == 0 for key in ("mean", "variance", "C4", "Q"))
        assert sample(8, 256, seed=9800, gamma=0) == (0, 0)

    def test_single_slice(self):
        assert sample(1, 32, seed=9801) == (0, 0)
        assert pin.finite(1)["mean"] == 0

    def test_narrow_slice_count(self):
        # At J = 0 the field evolution is exact for every slice count.
        x = pin.BETA * pin.GAMMA
        for m in (1, 8, 64):
            with self.subTest(m=m):
                ref = pin.finite(m, j=0)
                assert pin.finite(np.int8(m), j=0) == ref
                np.testing.assert_allclose(ref["Q"], 2 * x * tanh(x), atol=1e-12, rtol=0)

    def test_narrow_continuum_field(self):
        ref = pin.continuum(j=0, gamma=6)
        assert pin.continuum(j=0, gamma=np.int8(6)) == ref
        x = pin.BETA * 6
        np.testing.assert_allclose(ref["mean"], 2 * x * tanh(x), atol=1e-12, rtol=0)

    def test_narrow_rejection_parameters(self):
        expected = sample(8, 4096, seed=43, beta=16, j=8, gamma=0.125)
        assert sample(8, 4096, seed=43, beta=np.int8(16), j=np.int8(8), gamma=0.125) == expected

    def test_invalid_inputs(self):
        for m, n, gamma in ((0, 2, 0.8), (8, 1, 0.8), (8, 2, -0.8), (8, 2, np.nan)):
            with self.subTest(m=m, n=n, gamma=gamma), np.testing.assert_raises(ValueError):
                sample(m, n, seed=98, gamma=gamma)

    def test_proposal_limit(self):
        with np.testing.assert_raises_regex(RuntimeError, "1 of 2 paths"):
            sample(4, 2, seed=98, j=0, gamma=0, max_proposals=1)

    def test_sample_moments(self):
        n = 32768
        for m, seed in ((8, 9808), (32, 9832)):
            with self.subTest(m=m):
                mean, variance = sample(m, n, seed=seed)
                ref = pin.finite(m)
                v = ref["variance"]
                mean_se = sqrt(v / n)
                variance_se = sqrt((ref["C4"] - (n - 3) * v**2 / (n - 1)) / n)
                np.testing.assert_allclose(mean, ref["mean"], atol=6 * mean_se, rtol=0)
                np.testing.assert_allclose(variance, v, atol=6 * variance_se, rtol=0)

    def test_continuum_response(self):
        exact = pin.continuum()
        # Analytic four-level partition function, reproduced by running pin.py.
        np.testing.assert_allclose(
            [exact["mean"], exact["variance"]], [1.3601482509841332, 2.2850027686699255], atol=1e-12, rtol=0
        )
        q = np.array([pin.finite(m)["Q"] for m in (16, 32, 64)])
        bias = q - exact["mean"]
        ratios = np.abs(bias[:-1] / bias[1:])
        assert np.all((ratios >= 3.9) & (ratios <= 4.1))
        assert abs(bias[-1]) < 7.2e-5
        np.testing.assert_allclose((q[1] - q[2]) / 3, bias[-1], atol=2e-7, rtol=0)
