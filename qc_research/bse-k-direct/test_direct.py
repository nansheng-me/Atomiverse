"""Check the raw finite-Q attraction against a supercell projection."""

import unittest

import numpy as np
from direct import direct_kernel
from pin import ALPHA, model, reference


def assert_matrix(actual, expected):
    np.testing.assert_equal(actual.shape, (12, 12))
    np.testing.assert_equal(expected.shape, actual.shape)
    np.testing.assert_equal(np.isfinite(actual).all(), True)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False)


class TestDirectKernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        u, bare = model()
        cls.occ, cls.vir = u[:, :, :2], u[:, :, 2:]
        vq = np.fft.fft(bare, axis=0)
        cls.w = np.linalg.solve(np.eye(4) + ALPHA * vq, vq)
        pin = reference()
        cls.expected = np.array(pin["real"]) + 1j * np.array(pin["imag"])

    def test_finite_momentum_projection(self):
        kernel = direct_kernel(self.occ, self.vir, self.w, 1)
        assert_matrix(kernel, self.expected)
        assert_matrix(kernel, kernel.conj().T)
        # Rows 8:12 place the electron at k=0 for a k=2 hole.
        assert np.max(np.abs(kernel[8:, :8].imag)) > 1e-8

    def test_equivalent_negative_shift(self):
        assert_matrix(direct_kernel(self.occ, self.vir, self.w, np.int64(-2)), self.expected)

    def test_wrong_momentum_is_hermitian_but_fails_projection(self):
        wrong = direct_kernel(self.occ, self.vir, self.w, 0)
        assert_matrix(wrong, wrong.conj().T)
        assert np.max(np.abs(wrong - self.expected)) > 1e-8
        with np.testing.assert_raises(AssertionError):
            assert_matrix(wrong, self.expected)

    def test_one_sided_error_fails_hermiticity(self):
        broken = direct_kernel(self.occ, self.vir, self.w, 1)
        broken[0, 1] += 1e-5j
        with np.testing.assert_raises(AssertionError):
            assert_matrix(broken, broken.conj().T)

    def test_gamma_unequal_band_counts(self):
        # A hole on site 0 attracts the electron by 2 and 4 Ha on sites 1 and 2.
        # Rotate those sites to their symmetric and antisymmetric combinations.
        occ = np.array([[[1], [0], [0]]])
        vir = np.array([[[0, 0], [1, 1], [1, -1]]]) / np.sqrt(2)
        w = np.array([[[8, 2, 4], [2, 8, 0], [4, 0, 8]]])
        kernel = direct_kernel(occ, vir, w, 0)
        np.testing.assert_allclose(kernel, [[-3, 1], [1, -3]], atol=1e-12, rtol=0, equal_nan=False)

    def test_reject_invalid_dimensions(self):
        for args in (
            (self.occ[0], self.vir, self.w),
            (self.occ, self.vir[:2], self.w),
            (self.occ, self.vir[:, :-1], self.w),
            (self.occ[:, :, :0], self.vir, self.w),
            (self.occ, self.vir, self.w[:, :, :-1]),
        ):
            with self.subTest(shapes=[arg.shape for arg in args]), np.testing.assert_raises(ValueError):
                direct_kernel(*args, 1)

    def test_reject_nonfinite(self):
        for index, value in enumerate((np.inf, np.nan, -np.inf)):
            args = [self.occ.copy(), self.vir.copy(), self.w.copy()]
            args[index].flat[0] = value
            with self.subTest(index=index), np.testing.assert_raises(ValueError):
                direct_kernel(*args, 1)

    def test_reject_noninteger_shift(self):
        for shift in (True, 1.0, 0.5):
            with self.subTest(shift=shift), np.testing.assert_raises(TypeError):
                direct_kernel(self.occ, self.vir, self.w, shift)

    def test_reject_nonhermitian_block(self):
        w = self.w.copy()
        w[0, 0, 1] += 1e-5
        with np.testing.assert_raises_regex(ValueError, "Hermitian"):
            direct_kernel(self.occ, self.vir, w, 1)

    def test_reject_broken_reciprocity(self):
        w = self.w.copy()
        w[1, 0, 0] += 1e-5
        with np.testing.assert_raises_regex(ValueError, "reciprocal"):
            direct_kernel(self.occ, self.vir, w, 1)
