"""Check Schmidt entropy against closed forms and an explicit partial trace."""

import math
import unittest

import numpy as np
from entropy import bipartite_entropy
from pin import ATOL, CASES, dense_entropy, reduced_density, reduced_entropy


class TestBipartiteEntropy(unittest.TestCase):
    def test_analytic_and_dense_pins(self):
        for name, (state, analytic) in CASES.items():
            with self.subTest(case=name):
                dense = dense_entropy(state)
                contracted = reduced_entropy(reduced_density(state))
                np.testing.assert_allclose(contracted, analytic, atol=ATOL, rtol=0, equal_nan=False)
                actual = bipartite_entropy(state)
                np.testing.assert_allclose(dense, analytic, atol=ATOL, rtol=0, equal_nan=False)
                np.testing.assert_allclose(actual, analytic, atol=ATOL, rtol=0, equal_nan=False)
                np.testing.assert_allclose(actual, dense, atol=ATOL, rtol=0, equal_nan=False)

    def test_reduced_entropy_of_uniform_product(self):
        # The 4096 identical, exactly representable amplitudes give a rank-one projector.
        state = np.full((2048, 2), 1 / 64)
        for c in (state, state.T):
            with self.subTest(shape=c.shape):
                reference = reduced_entropy(reduced_density(c))
                np.testing.assert_allclose(reference, 0, atol=ATOL, rtol=0, equal_nan=False)
                np.testing.assert_allclose(bipartite_entropy(c), reference, atol=ATOL, rtol=0, equal_nan=False)

    def test_long_product_with_unequal_rows(self):
        # The normalized factors are (3/5, 4/5) and a uniform vector of length 10**6.
        state = np.repeat([[0.0006], [0.0008]], 1_000_000, axis=1)
        rho = reduced_density(state)
        np.testing.assert_allclose(rho, [[0.36, 0.48], [0.48, 0.64]], atol=ATOL, rtol=0, equal_nan=False)
        np.testing.assert_allclose(reduced_entropy(rho), 0, atol=ATOL, rtol=0, equal_nan=False)
        np.testing.assert_allclose(bipartite_entropy(state), 0, atol=ATOL, rtol=0, equal_nan=False)

    def test_reduced_entropy_rejects_negative_weight(self):
        with np.testing.assert_raises(ValueError):
            reduced_entropy(np.diag([1 + 2 * ATOL, -2 * ATOL]))

    def test_large_uniform_products_in_both_orientations(self):
        # Identical rows give one unit Schmidt weight, also after swapping A and B.
        for columns in (750_000, 500_000):
            state = np.full((2, columns), 1 / math.sqrt(2 * columns))
            for c in (state, state.T):
                with self.subTest(shape=c.shape):
                    np.testing.assert_allclose(bipartite_entropy(c), 0, atol=ATOL, rtol=0, equal_nan=False)

    def test_unequal_weights_in_both_orientations(self):
        # Each block has singular values 3 and 1, giving a 9:1 weight ratio.
        copies = 250_000
        state = np.tile([[2.0, 1.0], [1.0, 2.0]], (1, copies)) / math.sqrt(10 * copies)
        expected = -0.9 * math.log(0.9) - 0.1 * math.log(0.1)
        reference = reduced_entropy(reduced_density(state))
        np.testing.assert_allclose(reference, expected, atol=ATOL, rtol=0, equal_nan=False)
        for c in (state, state.T):
            with self.subTest(shape=c.shape):
                np.testing.assert_allclose(bipartite_entropy(c), expected, atol=ATOL, rtol=0, equal_nan=False)

    def test_removing_phases_fails_maximal_pin(self):
        state, maximal = CASES["maximal"]
        _, product = CASES["product"]
        stripped = np.abs(state)
        np.testing.assert_allclose(np.sum(stripped**2), 1, atol=ATOL, rtol=0, equal_nan=False)
        actual = bipartite_entropy(stripped)
        np.testing.assert_allclose(actual, product, atol=ATOL, rtol=0, equal_nan=False)
        with np.testing.assert_raises(AssertionError):
            np.testing.assert_allclose(actual, maximal, atol=ATOL, rtol=0, equal_nan=False)

    def test_keeps_small_positive_weights(self):
        p = 5e-13
        state = np.diag(np.sqrt([1 - p, p]))
        expected = -(1 - p) * math.log1p(-p) - p * math.log(p)
        # A complex change of basis on A leaves both weights unchanged.
        rotated = (np.array([[1, 1], [1j, -1j]]) / math.sqrt(2)) @ state
        reference = reduced_entropy(reduced_density(rotated))
        np.testing.assert_allclose(reference, expected, atol=ATOL, rtol=0, equal_nan=False)
        np.testing.assert_allclose(bipartite_entropy(state), expected, atol=ATOL, rtol=0, equal_nan=False)

    def test_rejects_invalid_shapes(self):
        for shape in [(), (1,), (1, 1, 1), (0, 2), (2, 0)]:
            with self.subTest(shape=shape), np.testing.assert_raises(ValueError):
                bipartite_entropy(np.ones(shape))

    def test_rejects_unsupported_dtypes(self):
        for dtype in [np.int64, np.float32, np.complex64]:
            with self.subTest(dtype=dtype), np.testing.assert_raises(TypeError):
                bipartite_entropy(np.ones((1, 1), dtype=dtype))

    def test_rejects_nonfinite_or_unnormalized_states(self):
        for value in [np.nan, np.inf, complex(1, np.nan), 0.0, 1.0 - 8e-13, 1.0 + 8e-13, 1e300]:
            with self.subTest(value=value), np.testing.assert_raises(ValueError):
                bipartite_entropy(np.array([[value]]))
