"""Exact blocking examples and a seeded stationary Gaussian regression."""

import math
import unittest
from fractions import Fraction

import numpy as np
from blocking import blocking
from pin import CORRELATIONS, LENGTHS, dense_blocking, dense_reference, mean_variance
from scipy.signal import lfilter


class TestBlocking(unittest.TestCase):
    def test_two_block_means(self):
        # Means 2 and 6 have sample variance 8. The second row is constant.
        q, single, pooled = blocking([[1, 3, 5, 7], [10, 10, 10, 10]], 2)
        np.testing.assert_array_equal(q, [4, 0])
        assert single == math.sqrt(2)
        assert pooled == 1

    def test_independent_translations(self):
        rows = np.arange(24).reshape(3, 8)[:, ::2]
        q, single, pooled = blocking(rows + np.array([[100], [-10], [4]]), np.int64(2))
        np.testing.assert_array_equal(q, [4, 4, 4])
        assert single == 2
        assert pooled == 2 / math.sqrt(3)

    def test_large_offsets(self):
        # Block means x - 1/2 and x + 1/2 give Q = 1/4 at every offset.
        for x in (0, 2**52 + 2, float(2**52 + 2), 2**60, 2**63 - 1, 2**64 - 2):
            with self.subTest(x=x):
                rows = [[x, x - 1, x, x + 1]]
                array = np.array(rows, dtype=np.uint64 if x >= 2**63 - 1 else None)
                for q, single, pooled in (blocking(rows, 2), blocking(array, 2), dense_blocking(array, 2)):
                    np.testing.assert_array_equal(q, [0.25])
                    assert single == pooled == 0.5

    def test_integer_list_beyond_uint64(self):
        x = 2**64 - 1
        rows = [[x, x - 1, x, x + 1]]
        # Object arrays can hold fixed-width scalars alongside Python integers.
        array = np.array([[np.uint64(x), np.uint64(x - 1), x, x + 1]], dtype=object)
        with np.errstate(over="raise"):
            for q, single, pooled in (blocking(rows, 2), blocking(array, 2), dense_blocking(array, 2)):
                np.testing.assert_array_equal(q, [0.25])
                assert single == pooled == 0.5

    def test_unsigned_block_size(self):
        x = 2**63 - 1
        rows = np.array([[x, x - 1, x, x + 1]], dtype=np.uint64)
        for estimate in (blocking, dense_blocking):
            with self.subTest(estimate=estimate.__name__):
                q, single, pooled = estimate(rows, np.uint64(2))
                np.testing.assert_array_equal(q, [0.25])
                assert single == pooled == 0.5

    def test_one_increment_in_long_blocks(self):
        # The two block means differ by 1/b even if their raw sums round alike.
        b = 4096
        for offset in (2.0**52, -(2.0**52)):
            rows = np.full((1, 2 * b), offset)
            rows[0, -1] += 1
            for estimate in (blocking, dense_blocking):
                with self.subTest(offset=offset, estimate=estimate.__name__):
                    q, single, pooled = estimate(rows, b)
                    np.testing.assert_array_equal(q, [(1 / (2 * b)) ** 2])
                    assert single == pooled == 1 / (2 * b)

    def test_integer_block_sums(self):
        # For two blocks Q = (difference of sums / (2b))**2.
        x = 2**63 - 1
        for row, b, se in (
            ([x, x, x, 1, 0, x, x, 1, x, 0], 5, 0),
            ([x, x, x, 0, x, x, x, 1], 4, 1 / 8),
        ):
            for estimate in (blocking, dense_blocking):
                with self.subTest(b=b, estimate=estimate.__name__):
                    q, single, pooled = estimate(np.array([row]), b)
                    np.testing.assert_array_equal(q, [se**2])
                    assert single == pooled == se

    def test_identical_block_means(self):
        for row in ([0.1] * 6, [0, 1] * 11):
            with self.subTest(row=row):
                q, single, pooled = blocking([row], 2)
                np.testing.assert_array_equal(q, [0])
                assert single == pooled == 0

    def test_opposite_samples_cancel_within_block(self):
        # Means 0 and 1/2 give Q = 1/16.
        q, single, pooled = blocking([[1e154, -1e154, 0, 1]], 2)
        np.testing.assert_array_equal(q, [0.0625])
        assert single == pooled == 0.25

    def test_block_sum_cancellation(self):
        x = 2.0**70
        # The first two blocks both sum to one. The other pair sums to one and zero.
        rows = np.array([[x, 1, -x, x, -x, 1], [x, 1, -x, 0, 0, 0]])
        for estimate in (blocking, dense_blocking):
            with self.subTest(estimate=estimate.__name__):
                q, _, _ = estimate(rows, 3)
                np.testing.assert_array_equal(q, [0, 1 / 36])

    def test_integer_chain_with_float_replica(self):
        x = 2**60
        rows = [[x, x + 1], [float(x), float(x)]]
        for estimate in (blocking, dense_blocking):
            with self.subTest(estimate=estimate.__name__):
                q, single, pooled = estimate(rows, 1)
                np.testing.assert_array_equal(q, [0.25, 0])
                assert single == math.sqrt(1 / 8)
                assert pooled == 0.25

    def test_extended_exponent_range(self):
        # The tiny terms cancel between blocks. Only the unit difference remains.
        tiny = np.finfo(np.longdouble).tiny
        rows = np.array([[tiny, 1, tiny, 0]])
        for estimate in (blocking, dense_blocking):
            with self.subTest(estimate=estimate.__name__):
                q, single, pooled = estimate(rows, 2)
                np.testing.assert_array_equal(q, [1 / 16])
                assert single == pooled == 0.25

    def test_subnormal_replica_variance(self):
        x = 2.0**-537
        rows = np.array([[-x, x]] + [[0.0, 0.0]] * 3)
        for estimate in (blocking, dense_blocking):
            with self.subTest(estimate=estimate.__name__):
                q, single, pooled = estimate(rows, 1)
                np.testing.assert_array_equal(q, [x**2, 0, 0, 0])
                assert single == x / 2
                assert pooled == x / 4

    def test_subnormal_variance_rounds_after_se(self):
        # Q lies between float64 subnormals, but its square root is exact.
        x = 3 * 2.0**-538
        for estimate in (blocking, dense_blocking):
            with self.subTest(estimate=estimate.__name__):
                q, single, pooled = estimate([[-x, x]], 1)
                np.testing.assert_array_equal(q, [x**2])
                assert single == pooled == x

    def test_finite_errors_for_large_samples(self):
        # For two opposite samples the single-chain SE equals their magnitude.
        for m, magnitude in ((1, 1e154), (8, 5e153)):
            with self.subTest(m=m), np.errstate(over="raise"):
                rows = [[-magnitude, magnitude]] * m
                for q, single, pooled in (blocking(rows, 1), dense_blocking(np.array(rows), 1)):
                    np.testing.assert_array_equal(q, np.full(m, magnitude**2))
                    assert single == magnitude
                    assert pooled == magnitude / math.sqrt(m)

    def test_invalid_sizes(self):
        for size in (True, np.bool_(True), np.timedelta64(2, "ns"), 2.0, 0, -1, 3, 4, 8):
            with self.subTest(size=size):
                np.testing.assert_raises(ValueError, blocking, [[1, 3, 5, 7]], size)

    def test_invalid_samples(self):
        for samples in (
            [1, 2],
            [[[1, 2]]],
            np.empty((0, 4)),
            [[]],
            [[1, np.inf]],
            [[np.nan, 0]],
            [[True, False]],
            [[1j, 2]],
            [["1", "2"]],
            [[2**64, None]],
        ):
            with self.subTest(samples=samples):
                np.testing.assert_raises(ValueError, blocking, samples, 1)


class TestStationaryMean(unittest.TestCase):
    def test_finite_signed_lag_sum(self):
        for rho in CORRELATIONS:
            assert mean_variance(1, rho) == 1
            assert mean_variance(2, rho) == (1 + rho) / 2
            for n in LENGTHS:
                with self.subTest(rho=rho, n=n):
                    _, dense = dense_reference(n, rho)
                    np.testing.assert_allclose(mean_variance(n, rho), dense, rtol=1e-13, atol=1e-15)

    def test_uncorrelated_numpy_scalars(self):
        for n, rho in ((np.int16(200), 0.0), (199, np.float16(0.0))):
            with self.subTest(n=n, rho=rho):
                assert float(mean_variance(n, rho)) == 1 / int(n)

    def test_nearly_alternating_chain(self):
        rho = math.nextafter(-1.0, 0.0)
        for n in (12, 16):
            with self.subTest(n=n):
                exact = sum(Fraction(rho) ** abs(i - j) for i in range(n) for j in range(n)) / n**2
                np.testing.assert_allclose(mean_variance(n, rho), float(exact), rtol=1e-15, atol=0)
                _, dense = dense_reference(n, rho)
                assert dense > 0
                np.testing.assert_allclose(dense, float(exact), rtol=1e-15, atol=0)

    def test_blocked_and_unblocked_errors(self):
        m, n, b = 2048, 512, 64
        k = n // b
        seeds = np.random.SeedSequence(98).spawn(len(CORRELATIONS))
        for rho, seed in zip(CORRELATIONS, seeds, strict=True):
            with self.subTest(rho=rho):
                covariance, variance = dense_reference(n, rho)
                expected = (mean_variance(b, rho) - variance) / (k - 1)
                assert abs(expected / variance - 1) < 0.03

                # Project the block covariance onto deviations from the row mean.
                c = covariance.reshape(k, b, k, b).mean(axis=(1, 3))
                h = np.eye(k) - np.ones((k, k)) / k
                a = h @ c @ h / (k * (k - 1))
                np.testing.assert_allclose(a.trace(), expected, rtol=1e-13, atol=1e-15)
                scatter = math.sqrt(2 * np.sum(a**2) / m)

                # The first draw is already stationary. Scale only the innovations.
                draws = np.random.default_rng(seed).standard_normal((m, n))
                draws[:, 1:] *= math.sqrt(1 - rho**2)
                samples = lfilter([1.0], [1.0, -rho], draws, axis=-1)
                observed = samples.mean(axis=1).var(ddof=1)
                assert abs(observed - variance) <= 5 * variance * math.sqrt(2 / (m - 1))

                q, single, pooled = blocking(samples, b)
                ref_q, ref_single, ref_pooled = dense_blocking(samples, b)
                np.testing.assert_allclose(q, ref_q, rtol=1e-13, atol=1e-15)
                np.testing.assert_allclose([single, pooled], [ref_single, ref_pooled], rtol=1e-13, atol=1e-15)
                assert abs(q.mean() - expected) <= 5 * scatter
                assert single == math.sqrt(q.mean())
                assert pooled == single / math.sqrt(m)
                error = abs(single / math.sqrt(variance) - 1)
                np.testing.assert_array_less(error, 0.05)
                if rho:
                    assert rho * (single - 1 / math.sqrt(n)) > 0

                _, naive, _ = blocking(samples, 1)
                naive_error = abs(naive / math.sqrt(variance) - 1)
                assert math.isfinite(naive_error)
                if rho:
                    np.testing.assert_raises(AssertionError, np.testing.assert_array_less, naive_error, 0.05)
                else:
                    np.testing.assert_array_less(naive_error, 0.05)
