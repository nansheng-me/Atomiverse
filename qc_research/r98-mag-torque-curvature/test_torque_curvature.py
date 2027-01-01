"""CPU regression against the quadratic energy expansion of the ring."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_less, assert_equal, assert_raises
from pin import EDGES, MODELS, STATES, J, analytic_hessian
from torque_curvature import torque_curvature

CURVATURE_ATOL = 5e-10


class TorqueCurvatureTest(unittest.TestCase):
    def test_integer_dimer_curvature(self):
        # At zero rotation both -64 cos²(theta) and -128 cos(theta) have curvature +128.
        edges = np.array([[0, 1]])
        for signs, j, k in (([1, 1], 0, 64), ([1, -1], -128, 0)):
            with self.subTest(j=j, k=k):
                args = np.array(signs, np.int8), edges, np.array([j], np.int8), np.array([k], np.int8)
                hessian = torque_curvature(*args, h=0.001)[2]
                assert_allclose(hessian[0, 0], 128, rtol=0, atol=CURVATURE_ATOL)
                assert_equal(analytic_hessian(*args)[0, 0], 128)

    def test_raw_hessians_and_step_convergence(self):
        uniform = np.tile(np.eye(2), (4, 1))
        for model, k in MODELS.items():
            for state, signs in STATES.items():
                with self.subTest(model=model, state=state):
                    reference = analytic_hessian(signs, EDGES, J, k)
                    coarse, fine, hessian = torque_curvature(signs, EDGES, J, k)
                    assert_allclose(hessian, reference, rtol=0, atol=CURVATURE_ATOL)
                    assert_allclose(hessian, hessian.T, rtol=0, atol=1e-11)
                    assert_allclose(hessian @ uniform, 0, rtol=0, atol=1e-11)
                    coarse_error = np.max(np.abs(coarse - reference))
                    fine_error = np.max(np.abs(fine - reference))
                    assert_array_less(fine_error, 0.3 * coarse_error)

    def test_recover_exchange_on_both_axes(self):
        left, right = EDGES.T
        for model, k in MODELS.items():
            aligned = torque_curvature(STATES["aligned"], EDGES, J, k)[2]
            alternating = torque_curvature(STATES["alternating"], EDGES, J, k)[2]
            for axis in (0, 1):
                with self.subTest(model=model, axis=axis):
                    row, col = 2 * left + axis, 2 * right + axis
                    same = -aligned[row, col]
                    opposite = -alternating[row, col]
                    assert_allclose((same - opposite) / 2, J, rtol=0, atol=5e-10)
                    recovered_k = (same + opposite) / 4
                    if model == "bilinear":
                        assert_allclose(recovered_k, 0, rtol=0, atol=5e-10)
                    else:
                        assert_allclose(recovered_k, k, rtol=0, atol=5e-10)

    def test_aligned_only_fit_fails_for_alternating_spins(self):
        k = MODELS["mixed"]
        effective_j = J + 2 * k
        for state, signs in STATES.items():
            with self.subTest(state=state):
                reference = analytic_hessian(signs, EDGES, J, k)
                fitted = torque_curvature(signs, EDGES, effective_j, np.zeros_like(k))[2]
                if state == "aligned":
                    assert_allclose(fitted, reference, rtol=0, atol=CURVATURE_ATOL)
                else:
                    assert_array_less(0.49, abs(fitted[0, 2] - reference[0, 2]))
                    with assert_raises(AssertionError):
                        assert_allclose(fitted, reference, rtol=0, atol=CURVATURE_ATOL)
