"""Check gauge-independent MPS observables and reject isolated defects."""

import unittest

import numpy as np
from canonical import mixed_canonical
from pin import complex_chain, dense, two_branch

TOL = 1e-12


def check_grams(sites, center):
    for i, site in enumerate(sites):
        if i < center:
            gram = np.einsum("aib,aic->bc", site.conj(), site)
            side = "left"
        elif i > center:
            gram = np.einsum("aib,cib->ac", site, site.conj())
            side = "right"
        else:
            continue
        np.testing.assert_allclose(
            gram, np.eye(len(gram)), atol=TOL, rtol=0, equal_nan=False, err_msg=f"{side} Gram at {i}"
        )


def check_norms(sites, center, dense_norm2, expected):
    for label, value in (("center", np.vdot(sites[center], sites[center]).real), ("dense", dense_norm2)):
        np.testing.assert_allclose(
            value, expected, atol=TOL * max(1, expected), rtol=0, equal_nan=False, err_msg=f"{label} squared norm"
        )


def check_amplitudes(actual, expected):
    np.testing.assert_equal(actual.shape, expected.shape)
    np.testing.assert_allclose(
        actual, expected, atol=TOL * max(1, np.linalg.norm(expected)), rtol=0, equal_nan=False, err_msg="amplitudes"
    )


class TestMixedCanonical(unittest.TestCase):
    def check_centers(self, sites, bonds_by_center=None):
        original = [site.copy() for site in sites]
        state, norm2 = dense(sites)
        for center in range(len(sites)):
            with self.subTest(center=center):
                out = mixed_canonical(sites, center)
                for i, (before, after, result) in enumerate(zip(original, sites, out, strict=True)):
                    np.testing.assert_array_equal(after, before)
                    np.testing.assert_equal(np.shares_memory(result, after), False)
                    shape = before.shape
                    if bonds_by_center is not None:
                        bonds = bonds_by_center[center]
                        shape = (bonds[i], before.shape[1], bonds[i + 1])
                    np.testing.assert_equal(result.shape, shape)
                    np.testing.assert_equal(np.isfinite(result).all(), True)
                actual, actual_norm2 = dense(out)
                check_amplitudes(actual, state)
                check_norms(out, center, actual_norm2, norm2)
                check_grams(out, center)

    def test_analytic_two_branch(self):
        sites = two_branch()
        state, norm2 = dense(sites)
        exact = np.zeros((2, 2, 2, 2), dtype=complex)
        exact[1, 1, 0, 0] = 2
        exact[0, 0, 1, 1] = 3j
        np.testing.assert_array_equal(state, exact)
        np.testing.assert_equal(norm2, 13)
        self.check_centers(sites)

    def test_complex_regression(self):
        self.check_centers(complex_chain())

    def test_product(self):
        self.check_centers([np.array([[[2], [1]]]), np.array([[[0.5], [-3.0]]], dtype=np.float32)])

    def test_product_precision(self):
        for dtype, values in ((np.int8, [2, 3]), (np.float32, [0.4, 0.8]), (np.complex64, [0.4j, 0.8])):
            with self.subTest(dtype=dtype):
                site = np.array(values, dtype=dtype).reshape(1, 2, 1)
                sites = [site, site]
                state, norm2 = dense(sites)
                x, y = site.ravel().tolist()
                expected = (abs(x) ** 2 + abs(y) ** 2) ** 2
                np.testing.assert_allclose(norm2, expected, atol=TOL, rtol=0)
                check_amplitudes(state, np.array([[x * x, x * y], [y * x, y * y]]))
                self.check_centers(sites)

    def test_single_site(self):
        self.check_centers([np.array([[[1j], [2]]])])

    def test_redundant_bonds_and_rank_deficiency(self):
        sites = [np.ones((1, 2, 5)), np.ones((5, 3, 4)), np.ones((4, 2, 1))]
        self.check_centers(sites, [(1, 5, 2, 1), (1, 2, 2, 1), (1, 2, 4, 1)])

    def test_reject_compensating_gauges(self):
        sites = complex_chain()
        state, norm2 = dense(sites)
        for center, outer, inner, side in ((2, 0, 1, "left"), (1, 3, 2, "right")):
            with self.subTest(side=side):
                out = mixed_canonical(sites, center)
                out[outer] *= 2
                out[inner] /= 2
                actual, actual_norm2 = dense(out)
                check_amplitudes(actual, state)
                check_norms(out, center, actual_norm2, norm2)
                with np.testing.assert_raises_regex(AssertionError, f"{side} Gram"):
                    check_grams(out, center)

    def test_reject_center_rescaling(self):
        sites = two_branch()
        _, norm2 = dense(sites)
        out = mixed_canonical(sites, 2)
        out[2] *= 2
        check_grams(out, 2)
        with np.testing.assert_raises_regex(AssertionError, "center squared norm"):
            check_norms(out, 2, dense(out)[1], norm2)

    def test_reject_phase_flip(self):
        sites = two_branch()
        state, norm2 = dense(sites)
        out = mixed_canonical(sites, 1)
        out[1] *= -1
        actual, actual_norm2 = dense(out)
        check_grams(out, 1)
        check_norms(out, 1, actual_norm2, norm2)
        with np.testing.assert_raises_regex(AssertionError, "amplitudes"):
            check_amplitudes(actual, state)

    def test_invalid_center(self):
        for center, error in ((-1, ValueError), (4, ValueError), (1.5, TypeError), (True, TypeError)):
            with self.subTest(center=center), np.testing.assert_raises_regex(error, "center"):
                mixed_canonical(two_branch(), center)

    def test_invalid_sites(self):
        cases = [
            ([], "nonempty"),
            ([np.ones((1, 2))], "three positive"),
            ([np.ones((1, 0, 1))], "three positive"),
            ([np.ones((2, 2, 1))], "left bond"),
            ([np.ones((1, 2, 2))], "right end"),
            ([np.ones((1, 2, 2)), np.ones((3, 2, 1))], "left bond"),
            ([np.full((1, 2, 1), np.nan)], "finite"),
            ([np.full((1, 2, 1), complex(0, np.inf))], "finite"),
        ]
        for sites, message in cases:
            with self.subTest(message=message), np.testing.assert_raises_regex(ValueError, message):
                mixed_canonical(sites, 0)
        with np.testing.assert_raises_regex(TypeError, "real or complex"):
            mixed_canonical([np.array([[["x"]]])], 0)
