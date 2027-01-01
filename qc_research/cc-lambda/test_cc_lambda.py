"""Unit and bilinear regression checks for the real Hubbard dimer."""

import unittest
from fractions import Fraction

import numpy as np
from cc_lambda import DimerJacobian
from pin import jacobian, reference

# Exact output of python -B qc_research/cc-lambda/pin.py, in Hartree.
PIN = {
    "J": (
        (Fraction(-9, 8), Fraction(0), Fraction(-1, 2)),
        (Fraction(0), Fraction(-3, 2), Fraction(-1, 2)),
        (Fraction(-7, 8), Fraction(5, 8), Fraction(11, 8)),
    ),
    "Jv": (Fraction(-21, 32), Fraction(3, 8), Fraction(1, 2)),
    "JTlambda": (Fraction(13, 32), Fraction(-1, 16), Fraction(15, 16)),
    "bilinear": Fraction(107, 128),
}
T = (1 / 8, -1 / 4, 1 / 8)
V = np.array([1, -2, 3]) / 4
LEFT = np.array([-3, 1, 2]) / 4


def check_ha(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    assert np.shape(actual) == expected.shape
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False)


class TestDimerJacobian(unittest.TestCase):
    def test_exact_oracle(self):
        assert reference() == PIN

    def test_right_basis_columns(self):
        check_ha(DimerJacobian(T).right(np.eye(3)), PIN["J"])

    def test_left_basis_columns(self):
        check_ha(DimerJacobian(T).left(np.eye(3)), np.asarray(PIN["J"]).T)

    def test_mixed_bilinear_identity(self):
        op = DimerJacobian(T)
        right, left = op.right(V), op.left(LEFT)
        check_ha(right, PIN["Jv"])
        check_ha(left, PIN["JTlambda"])
        check_ha(LEFT @ right, PIN["bilinear"])
        check_ha(left @ V, PIN["bilinear"])
        check_ha(LEFT @ right, left @ V)

    def test_reject_right_action_substituted_for_adjoint(self):
        matrix = PIN["J"]
        assert abs(matrix[0][2] - matrix[2][0]) > Fraction(1, 1000)
        op = DimerJacobian(T)
        alpha, _, double = np.eye(3)
        scalar = alpha @ op.right(double)
        check_ha(scalar, op.left(alpha) @ double)
        wrong = op.right(alpha) @ double
        check_ha(wrong, matrix[2][0])
        with np.testing.assert_raises(AssertionError):
            check_ha(scalar, wrong)

    def test_zero_amplitudes_retain_single_residuals(self):
        zero = (Fraction(0),) * 3
        matrix = np.asarray(jacobian(zero), dtype=np.float64)
        op = DimerJacobian(np.zeros(3))
        check_ha(op.right(np.eye(3)), matrix)
        check_ha(op.left(np.eye(3)), matrix.T)

    def test_zero_amplitudes_without_hopping(self):
        op = DimerJacobian(np.zeros(3), hopping=0)
        # The reference is an eigenstate. Only the excitation energy gaps remain.
        gaps = np.diag([-5 / 4, -5 / 4, 3 / 2])
        check_ha(op.right(np.eye(3)), gaps)
        check_ha(op.left(np.eye(3)), gaps)

    def test_reject_invalid_coordinates(self):
        op = DimerJacobian(T)
        for invalid in ([1, 2], [0, np.nan, 1], np.array([1j, 2, 3])):
            for action in (DimerJacobian, op.right, op.left):
                with self.subTest(action=action, invalid=invalid), np.testing.assert_raises(ValueError):
                    action(invalid)
