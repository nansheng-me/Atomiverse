"""Fixed-filling tests for the frozen spin dimer."""

import unittest

import numpy as np
from lkag import curvatures
from pin import ASYMMETRIC, SYMMETRIC, analytic, dense

DENSE_TOL = 2e-9


class TestCurvatures(unittest.TestCase):
    def test_exact_symmetric_levels(self):
        expected = (1 / 6, -1 / 3)
        np.testing.assert_allclose(analytic(2, 1), expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(analytic(np.float32(2), np.float32(1)), expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(curvatures(*SYMMETRIC), expected, rtol=0, atol=1e-12)

    def test_integer_filling_order(self):
        for counts in ((2, 1), (np.uint64(2), np.uint64(1)), (np.uint64(2), 1)):
            with self.subTest(counts=counts):
                actual = curvatures(*SYMMETRIC, fillings=counts)
                np.testing.assert_allclose(actual, (-1 / 3, 1 / 6), rtol=0, atol=1e-12)

    def test_asymmetric_mixed_spin_filling(self):
        # pin.py, NumPy 2.6.0, asymmetric h=0.01 lines in requested N=2,1 order.
        expected = (-0.13754668579150456, 0.06807801844033179)
        actual = curvatures(*ASYMMETRIC, fillings=(2, 1))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=DENSE_TOL)

    def test_equal_occupation_poles(self):
        # b=t gives levels -2, 0, 0, 2. At N=1 both zero poles are empty.
        with np.errstate(divide="raise", invalid="raise"):
            value = curvatures(0, 0, 1, 1, 1, fillings=(1,))
        np.testing.assert_allclose(value, [1 / 8], rtol=0, atol=1e-12)

    def test_closed_fermi_gap(self):
        with np.testing.assert_raises_regex(ValueError, "Fermi gap"):
            curvatures(0, 0, 1, 1, 1, fillings=(2,))
        with np.testing.assert_raises_regex(ValueError, "Fermi gap"):
            dense(0, 0, 1, 1, 1, h=0.01)

    def test_shifted_float32_crossing(self):
        # At b=t a common site shift moves both middle levels to 1 eV.
        b = np.float32(0.1)
        model = (np.float32(1), np.float32(1), b, b, b)
        with np.testing.assert_raises_regex(ValueError, "Fermi gap"):
            curvatures(*model, fillings=(2,))
        with np.testing.assert_raises_regex(ValueError, "Fermi gap"):
            dense(*model, h=0.01)
        np.testing.assert_allclose(curvatures(*model, fillings=(1,)), [float(b) / 8], rtol=0, atol=1e-12)

    def test_invalid_counts(self):
        for counts in (
            (0,),
            (3,),
            (1.5,),
            (np.uint64(2), 1.0),
            (True, 2),
            (np.timedelta64(1, "s"),),
            (),
            np.array([], dtype=int),
        ):
            with self.subTest(counts=counts), np.testing.assert_raises_regex(ValueError, "fillings"):
                curvatures(*SYMMETRIC, fillings=counts)


class TestRotationRegression(unittest.TestCase):
    def test_fixed_filling_curvature(self):
        for model in (SYMMETRIC, ASYMMETRIC):
            with self.subTest(model=model):
                coarse, coarse_gaps = dense(*model, h=0.02)
                fine, fine_gaps = dense(*model, h=0.01)
                np.testing.assert_array_less(0.75, coarse_gaps)
                np.testing.assert_array_less(0.75, fine_gaps)
                np.testing.assert_allclose(coarse, fine, rtol=0, atol=2e-8)
                spectral = curvatures(*model)
                np.testing.assert_allclose(spectral, fine, rtol=0, atol=DENSE_TOL)
                for n, reference in enumerate(fine):
                    with self.subTest(filling=n + 1), np.testing.assert_raises(AssertionError):
                        np.testing.assert_allclose(spectral[n] / 2, reference, rtol=0, atol=DENSE_TOL)
