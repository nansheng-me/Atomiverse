"""Pure limits, ensemble regression and input contracts for state_average."""

import json
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_less, assert_equal, assert_raises
from state_average import state_average

PIN = json.loads(Path(__file__).with_name("pin.json").read_text())
ROOTS = np.array(PIN["roots"])
U, V = np.array(PIN["u"]), np.array(PIN["v"])
CLOSED, OPEN, MIXED = PIN["cases"]
TOL = {"atol": 1e-12, "rtol": 0, "equal_nan": False}


class TestStateAverage(unittest.TestCase):
    def test_pure_limits_and_ensemble(self):
        assert_equal(PIN["tolerances"], TOL)
        for case, weights in zip(PIN["cases"], ([1, 0], [0, 1], [0.75, 0.25]), strict=True):
            with self.subTest(weights=weights):
                assert_equal(case["weights"], weights)
                one, two = state_average(ROOTS, weights)
                assert_equal(one.shape, (2, 2))
                assert_equal(two.shape, (2, 2, 2, 2))
                assert_allclose(one, case["rdm1"], **TOL)
                assert_allclose(two, case["rdm2"], **TOL)
                assert_allclose(one.trace(), 2, **TOL)
                assert_allclose(np.einsum("ppss", two), 2, **TOL)
                assert_allclose(np.einsum("pqss->pq", two), one, **TOL)

    def test_singlet_occupations(self):
        closed, _ = state_average(ROOTS, [1, 0])
        opened, _ = state_average(ROOTS, [0, 1])
        assert_allclose(closed, 2 * np.outer(U, U), **TOL)
        assert_allclose(opened, np.eye(2), **TOL)

    def test_opposite_spin_determinant(self):
        # Occupied orbitals 0 alpha and 2 beta give two ordered pairs.
        roots = np.zeros((1, 3, 3))
        roots[0, 0, 2] = 1
        one, two = state_average(roots, [1])
        expected = np.zeros((3, 3, 3, 3))
        expected[0, 0, 2, 2] = expected[2, 2, 0, 0] = 1
        assert_allclose(one, np.diag([1, 0, 1]), **TOL)
        assert_allclose(two, expected, **TOL)

    def test_root_sign_invariance(self):
        one, two = state_average([ROOTS[0], -ROOTS[1]], MIXED["weights"])
        assert_allclose(one, MIXED["rdm1"], **TOL)
        assert_allclose(two, MIXED["rdm2"], **TOL)

    def test_near_pure_limit(self):
        epsilon = 1e-9
        actual = state_average(ROOTS, [1 - epsilon, epsilon])
        for tensor, key in zip(actual, ("rdm1", "rdm2"), strict=True):
            reference = (1 - epsilon) * np.array(CLOSED[key]) + epsilon * np.array(OPEN[key])
            assert_allclose(tensor, reference, **TOL)

    def test_coherent_superposition_fails_both_ensemble_pins(self):
        coherent = np.sqrt(MIXED["weights"]) @ ROOTS.reshape(2, -1)
        one, two = state_average(coherent.reshape(1, 2, 2), [1])
        assert_allclose(one.trace(), 2, **TOL)
        assert_allclose(np.einsum("ppss", two), 2, **TOL)
        assert_equal(one.shape, (2, 2))
        assert_equal(two.shape, (2, 2, 2, 2))
        with assert_raises(AssertionError):
            assert_allclose(one, MIXED["rdm1"], **TOL)
        with assert_raises(AssertionError):
            assert_allclose(two, MIXED["rdm2"], **TOL)
        assert_array_less(0.1, abs(U @ (one - MIXED["rdm1"]) @ V))

    def test_accepted_roundoff_is_not_rescaled(self):
        weight = 1 - 5e-13
        one, two = state_average([[[1]]], [weight])
        assert_equal(one[0, 0], 2 * weight)
        assert_equal(two[0, 0, 0, 0], 2 * weight)

    def test_validation_before_float64_rounding(self):
        # Stay inside tolerance even where longdouble aliases float64.
        weight = np.nextafter(np.longdouble("1.00000000000099999"), 1)
        amplitude = np.nextafter(np.longdouble("1.00000000000049999"), 1)
        for c, w in ((1, weight), (amplitude, 1)):
            with self.subTest(amplitude=c, weight=w):
                one, two = state_average([[[c]]], [w])
                expected = 2 * float(w) * float(c) ** 2
                assert_equal(one.dtype, np.float64)
                assert_equal(two.dtype, np.float64)
                assert_equal(one[0, 0], expected)
                assert_equal(two[0, 0, 0, 0], expected)

    def test_invalid_probabilities(self):
        for weights in (
            [1],
            [[1, 0]],
            [1.25, -0.25],
            [1, -np.finfo(np.longdouble).tiny],
            np.array([1, 1e-8], dtype=np.float32),
            [np.nan, 0],
            [0, np.inf],
            [1, 0j],
            [0, 0],
            [1, 1],
            [0.5, 0.5 - 2e-12],
        ):
            with self.subTest(weights=weights), assert_raises(ValueError):
                state_average(ROOTS, weights)

    def test_root_shape_and_type(self):
        for roots in (ROOTS[0], ROOTS[:, :, :1], ROOTS[:, :0, :0], ROOTS * 1j):
            with self.subTest(shape=roots.shape, dtype=roots.dtype), assert_raises(ValueError):
                state_average(roots, [1, 0])
        with assert_raises(ValueError):
            state_average(ROOTS[:0], [])

    def test_zero_weight_still_requires_valid_root(self):
        roots = np.array([np.diag([1, 0]), np.diag([1, 1e-4])], dtype=np.float32)
        with assert_raises(ValueError):
            state_average(roots, [1, 0])
        for value in (0, 1 + 2e-12, np.nan, np.inf):
            with self.subTest(value=value), assert_raises(ValueError):
                state_average([ROOTS[0], value * ROOTS[1]], [1, 0])
