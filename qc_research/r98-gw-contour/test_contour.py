"""Two-level GW regressions against the exact rational pole sum."""

import unittest
import warnings
from fractions import Fraction

import numpy as np
from contour import contour
from numpy.testing import assert_allclose
from pin import FREQUENCIES, RESIDUES, direct


class TestContour(unittest.TestCase):
    def test_diagonal_self_energy(self):
        expected = np.array([[direct(p, w) for p in (0, 1)] for w in FREQUENCIES])
        assert expected.shape == (13, 2)
        for nodes in (32, 64):
            with self.subTest(nodes=nodes):
                sigma = contour(FREQUENCIES, nodes).sigma
                assert np.isfinite(sigma).all()
                assert_allclose(sigma, expected, atol=1e-12, rtol=1e-12)

    def test_imaginary_axis_and_order_convergence(self):
        x = np.array(FREQUENCIES)[:, None] - [-0.5, 0.5]
        exact = (np.sign(x) / (1.5 + np.abs(x))) @ np.array(RESIDUES, float).T
        low = contour(FREQUENCIES, 32)
        high = contour(FREQUENCIES, 64)
        for result in (low, high):
            assert_allclose(result.imaginary_axis, exact, atol=1e-12, rtol=0)
        assert_allclose(low.imaginary_axis, high.imaginary_axis, atol=1e-12, rtol=0)
        assert_allclose(low.sigma, high.sigma, atol=1e-12, rtol=0)

    def test_no_crossing(self):
        np.testing.assert_array_equal(contour([0, 0.125, -0.125]).crossing, 0)

    def test_half_residue_at_orbital_energy(self):
        expected = np.array(RESIDUES, float).T * np.array([[1], [-1]]) / 1.5
        assert_allclose(contour([-0.5, 0.5]).crossing, expected, atol=1e-12, rtol=0)

    def test_omitting_crossing_fails_on_both_sides_of_both_poles(self):
        for pole in (-2, 2):
            for side in (-1, 1):
                w = pole + side * 2.0**-20
                incomplete = contour(w).imaginary_axis
                for p in (0, 1):
                    with self.subTest(w=w, p=p):
                        ref = direct(p, w)
                        assert abs(incomplete[p] - ref) > 1e-12 + 1e-12 * abs(ref)

    def test_reject_active_poles_before_division(self):
        with np.errstate(divide="raise", invalid="raise"):
            for pole in (-2, 2):
                for offset in (0, -(2.0**-41), 2.0**-41):
                    with self.subTest(pole=pole, offset=offset):
                        np.testing.assert_raises_regex(ValueError, "self-energy pole", contour, [0, pole + offset])

    def test_pole_window_before_rounding(self):
        # Inside, on and outside the boundary all round to the same float64.
        for pole in (-2, 2):
            for side in (-1, 1):
                outside = pole + side * Fraction(100001, 10**17)
                for distance in (Fraction(99999, 10**17), Fraction(1, 10**12)):
                    w = pole + side * distance
                    with self.subTest(w=w):
                        assert float(w) == float(outside)
                        for entry in (w, np.array(w)):
                            np.testing.assert_raises_regex(ValueError, "self-energy pole", contour, [0, entry])
                ref = [direct(p, float(outside)) for p in (0, 1)]
                assert_allclose(contour(outside).sigma, ref, atol=1e-12, rtol=1e-12)
                assert_allclose(contour([0, np.array(outside)]).sigma[1], ref, atol=1e-12, rtol=1e-12)

        if np.finfo(np.longdouble).eps < np.finfo(float).eps:
            w = np.longdouble("2.00000000000099999")
            np.testing.assert_raises_regex(ValueError, "self-energy pole", contour, w)

    def test_fraction_with_numpy_integers(self):
        for dtype, denominator in ((np.int32, 8), (np.int64, 10**8)):
            w = Fraction(dtype(1), dtype(denominator))
            with self.subTest(dtype=dtype), np.errstate(over="raise"):
                ref = [direct(p, float(w)) for p in (0, 1)]
                assert_allclose(contour(w).sigma, ref, atol=1e-12, rtol=1e-12)

    def test_uncrossed_screening_singularities(self):
        with np.errstate(divide="raise", invalid="raise"):
            for w in (-1, 1):
                assert_allclose(contour(w).sigma, [direct(p, w) for p in (0, 1)], atol=1e-12, rtol=0)

    def test_resolve_separated_frequency_scales(self):
        for w in (-0.5 - 2.0**-20, 0.5000001, 500.0, 1e15):
            with self.subTest(w=w), np.errstate(divide="raise", invalid="raise"):
                assert_allclose(contour(w, 32).sigma, [direct(p, w) for p in (0, 1)], atol=1e-12, rtol=0)

    def test_large_frequency_tail(self):
        limit = float(np.finfo(float).max)
        frequencies = [-limit, -1e155, 0.125, 1e155, limit]
        expected = [[direct(p, w) for p in (0, 1)] for w in frequencies]
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            assert_allclose(contour(frequencies).sigma, expected, atol=0, rtol=1e-12)

    def test_reject_complex_in_object_batch_before_conversion(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for value in (np.complex128(1 + 3j), np.array(1 + 0j)):
                np.testing.assert_raises(ValueError, contour, [Fraction(1, 8), value])

    def test_reject_nonreal_or_nonfinite_frequencies(self):
        for w in (1j, np.inf, np.nan):
            np.testing.assert_raises(ValueError, contour, w)
