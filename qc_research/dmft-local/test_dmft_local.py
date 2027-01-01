"""Compare the CPU local Green function at zero self-energy with analytic poles."""

import unittest
from functools import partial

import numpy as np
from fixtures.dmft.dmft import local_matrix
from pin_dmft_local import ARCHIVE, ATOL, FREE_ATOL, MULTIPLICITIES, pole_trace


class TestLocalMatrix(unittest.TestCase):
    def test_free_level(self):
        sigma = np.zeros((1, 1, 1), dtype=np.complex128)
        g, _ = local_matrix(np.array([1j]), np.zeros((1, 1, 1)), [1.0], sigma)
        np.testing.assert_allclose(g.item(), -1j, atol=FREE_ATOL, rtol=0, equal_nan=False)

    def test_weighted_trace(self):
        with np.load(ARCHIVE, allow_pickle=False) as data:
            h, z = data["h"], data["z"]
            expected = pole_trace(data["bands_ha"], z, MULTIPLICITIES)
        np.testing.assert_equal(expected.shape, (64,))
        np.asarray_chkfinite(expected)
        sigma = np.zeros((len(z), *h.shape[1:]), dtype=np.complex128)

        def dense_trace(weights):
            g, _ = local_matrix(z, h, weights, sigma)
            trace = g.trace(axis1=-2, axis2=-1)
            np.testing.assert_equal(trace.shape, expected.shape)
            return np.asarray_chkfinite(trace)

        compare = partial(np.testing.assert_allclose, desired=expected, atol=ATOL, rtol=0, equal_nan=False)
        compare(dense_trace(MULTIPLICITIES))
        compare(dense_trace(3 * np.array(MULTIPLICITIES)))

        # Drop the multiplicities only on the dense side. Reject a numerical mismatch.
        uniform = dense_trace(np.ones(len(h)))
        assert np.max(np.abs(uniform - expected)) > ATOL
        np.testing.assert_raises(AssertionError, compare, uniform)
