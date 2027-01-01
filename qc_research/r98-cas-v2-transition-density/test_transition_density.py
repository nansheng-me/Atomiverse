"""Regression pins for annihilation-first one-particle transitions."""

import unittest

import numpy as np
from pin import LEFT, RIGHT, A, B, C, D, dense
from transition_density import transition_density

# PySCF 2.15.1 direct_spin1.trans_rdm1s, pin.py cases["L,R"]["pyscf"]["real"].
# A <-> B crosses α1. Removing β2 from C and restoring β0 crosses two α modes twice.
ALPHA = np.array([[1, 0, -1], [0, 0, 0], [1, 0, -1]]) / np.sqrt(12)
BETA = np.zeros((3, 3))
BETA[2, 0] = 2 / np.sqrt(12)
PIN = np.zeros((6, 6))
PIN[:3, :3] = ALPHA
PIN[3:, 3:] = BETA


def check_close(actual, expected):
    np.testing.assert_array_equal(np.isfinite(actual), True)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=False)


class TestTransitionDensity(unittest.TestCase):
    def test_orthogonal_transition(self):
        check_close(np.vdot(LEFT, LEFT), 1)
        check_close(np.vdot(RIGHT, RIGHT), 1)
        check_close(np.vdot(LEFT, RIGHT), 0)
        matrix = transition_density(LEFT, RIGHT)
        np.testing.assert_equal(matrix.dtype, np.complex128)
        np.testing.assert_equal(matrix.shape, (6, 6))
        check_close(matrix, dense(LEFT, RIGHT))
        check_close(matrix, PIN)
        check_close(matrix[:3, :3], ALPHA)
        check_close(matrix[3:, 3:], BETA)
        check_close(matrix[:3, :3] + matrix[3:, 3:], ALPHA + BETA)
        check_close(matrix[:3, 3:], 0)
        check_close(matrix[3:, :3], 0)
        check_close(matrix.trace(), 3 * np.vdot(LEFT, RIGHT))

    def test_trace_cannot_detect_transposition(self):
        transposed = transition_density(LEFT, RIGHT).T
        check_close(transposed.trace(), 0)
        with np.testing.assert_raises(AssertionError):
            check_close(transposed, PIN)

    def test_single_substitutions_and_forbidden_double(self):
        # pin.py real cases B,A and A,C each have a single signed entry. D,A has none.
        alpha_single = np.zeros((6, 6))
        alpha_single[0, 2] = -1
        beta_single = np.zeros((6, 6))
        beta_single[5, 3] = 1
        for bra, ket, expected in [(B, A, alpha_single), (A, C, beta_single), (D, A, np.zeros((6, 6)))]:
            with self.subTest(bra=bra, ket=ket):
                matrix = transition_density(bra, ket)
                check_close(matrix, expected)
                check_close(matrix, dense(bra, ket))

    def test_same_state(self):
        matrix = transition_density(LEFT, LEFT)
        check_close(matrix, dense(LEFT, LEFT))
        check_close(matrix, matrix.conj().T)
        check_close(matrix.trace(), 3 * np.vdot(LEFT, LEFT))
        check_close(matrix[:3, :3].trace(), 2)
        check_close(matrix[3:, 3:].trace(), 1)

    def test_independent_phases_and_adjoint(self):
        for phi, theta in [(0.0, 0.0), (0.37, 0.0), (0.0, -0.61), (0.37, -0.61)]:
            with self.subTest(phi=phi, theta=theta):
                bra = np.exp(1j * phi) * LEFT
                ket = np.exp(1j * theta) * RIGHT
                matrix = transition_density(bra, ket)
                check_close(matrix, np.exp(1j * (theta - phi)) * PIN)
                check_close(matrix, dense(bra, ket))
                check_close(transition_density(ket, bra), matrix.conj().T)

    def test_complex_coefficients_on_all_determinants(self):
        indices = np.arange(9).reshape(3, 3)
        bra = np.exp(0.27j * indices) / 3
        ket = np.exp(-0.13j * indices**2) / 3
        matrix = transition_density(bra, ket)
        check_close(matrix, dense(bra, ket))
        check_close(matrix.trace(), 3 * np.vdot(bra, ket))
        check_close(transition_density(ket, bra), matrix.conj().T)

    def test_invalid_inputs(self):
        for bad in [LEFT.ravel(), np.full((3, 3), np.nan), np.full((3, 3), np.inf)]:
            with np.testing.assert_raises(ValueError):
                transition_density(bad, RIGHT)
            with np.testing.assert_raises(ValueError):
                transition_density(LEFT, bad)
        large = np.full((3, 3), 1e154)
        with np.testing.assert_raises(FloatingPointError):
            transition_density(large, large)
