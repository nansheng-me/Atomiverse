"""Analytic and signed-residue checks for the matrix Pick test."""

import unittest

import numpy as np
from bath import check_bath, pick_matrix

Z = np.array([1j, 3j])


def samples(a):
    """Evaluate the two signed poles in the original complex orbital basis."""
    plus = np.array([1, 1j]) / np.sqrt(2)
    minus = plus.conj()
    residue = np.outer(minus, minus.conj()) + a * np.outer(plus, plus.conj())
    z = Z[:, None, None]
    return np.eye(2) / (z - 1) + residue / (z + 1)


class BathTest(unittest.TestCase):
    def test_pick_matrix_frequency_orbital_order(self):
        # Single pole at E = 0 with a rank-one residue vv†.
        v = np.array([1, 2j, -1j])
        delta = np.outer(v, v.conj()) / Z[:, None, None]
        column = np.kron(1 / Z, v)
        matrix = pick_matrix(Z, delta)
        np.testing.assert_array_equal(matrix, matrix.conj().T)
        np.testing.assert_allclose(matrix, np.outer(column, column.conj()), atol=1e-12, rtol=0)

    def test_signed_residue_spectra(self):
        # Offline pin.py roots for r = a and r = 1, sorted together.
        cases = (
            (0.25, [0.013579192629975978, 0.034314575050761964, 0.736420807370024, 1.1656854249492379], False),
            (0, [0.0, 0.034314575050761964, 0.6, 1.1656854249492379], False),
            (-0.25, [-0.021221445044902615, 0.034314575050761964, 0.4712214450449026, 1.1656854249492379], True),
        )
        for a, expected, violation in cases:
            with self.subTest(a=a):
                spectrum, rejected = check_bath(Z, samples(a))
                np.testing.assert_allclose(spectrum, expected, atol=1e-12, rtol=0)
                np.testing.assert_equal(rejected, violation)

    def test_violation_requires_both_frequencies_and_both_orbitals(self):
        delta = samples(-0.25)
        loss = (delta.conj().swapaxes(1, 2) - delta) / (2j)
        np.testing.assert_allclose(np.linalg.eigvalsh(loss)[:, 0], [0.375, 0.225], atol=1e-12, rtol=0)
        for orbital in range(2):
            diagonal = delta[:, orbital, orbital]
            spectrum, rejected = check_bath(Z, diagonal[:, None, None])
            assert spectrum[0] > 0.0186
            assert not rejected
        assert check_bath(Z, delta)[1]

    def test_rank_one_bath_has_two_zero_modes(self):
        # K = 16384 times the all-ones matrix.
        spectrum, rejected = check_bath([1j / 128], -128j * np.ones((1, 3, 3)))
        assert not rejected
        np.testing.assert_allclose(spectrum[:2], [0, 0], atol=1e-12, rtol=0)

    def test_ascending_spectrum_across_refinement_boundary(self):
        # The block is tI + vvᵀ for v = (96, 320), plus a positive diagonal step.
        # Its lower mode can round to t, then refine above the isolated neighbor.
        t = 1 / 16
        matrix = np.diag([0, np.nextafter(t, np.inf), np.nextafter(9216 + t, np.inf), 102400 + t, 2**22])
        matrix[2, 3] = matrix[3, 2] = 30720
        omega = 2.0**-12
        spectrum, rejected = check_bath([1j * omega], -1j * omega * matrix[None])
        assert np.all(np.diff(spectrum) >= 0)
        assert not rejected

    def test_rank_one_loss_with_exact_and_rounded_quotients(self):
        # K = L / omega has null vector (3, -1) at either frequency.
        loss = 182.0 * np.outer([1, 3], [1, 3])
        for omega in (91 / 8192, 3 / 8192):
            with self.subTest(omega=omega):
                z, delta = [1j * omega], -1j * loss[None]
                np.testing.assert_array_equal(pick_matrix(z, delta), loss / omega)
                spectrum, rejected = check_bath(z, delta)
                assert not rejected
                np.testing.assert_allclose(spectrum[0], 0, atol=1e-12, rtol=0)

    def test_off_diagonal_loss_step_survives_division(self):
        omega = 3 / 8192
        x = np.nextafter(6.0, np.inf)
        loss = np.array([[6, x], [x, 6]])
        z, delta = [1j * omega], -1j * loss[None]
        np.testing.assert_array_equal(pick_matrix(z, delta), loss / omega)
        spectrum, rejected = check_bath(z, delta)
        # The antisymmetric mode has eigenvalue (6 - x) / omega.
        assert rejected
        np.testing.assert_allclose(spectrum[0], (6 - x) / omega, atol=1e-12, rtol=0)

    def test_division_rounds_to_cutoff_with_large_spectator(self):
        # The binary value of 3e-12 exceeds three times the binary cutoff
        # magnitude by 2**-92, but the quotient rounds to 1e-12.
        delta = 1j * np.diag([3e-12, -3 * 65536])[None]
        spectrum, rejected = check_bath([3j], delta)
        np.testing.assert_equal(spectrum[0], -1e-12)
        assert rejected

    def test_one_ulp_residue_change_breaks_causality(self):
        # The Rayleigh quotient along (3, -1) is -9 * 2**-39 / 10.
        delta = -128j * np.array([[[1, 3], [3, 9]]])
        delta[0, 0, 0] = -1j * np.nextafter(128.0, 0.0)
        spectrum, rejected = check_bath([1j / 128], delta)
        assert rejected
        assert spectrum[0] < -1e-12

    def test_complex_mode_at_cutoff_with_large_spectator(self):
        # The 2x2 block has eigenvalues x +/- 2e-12.
        for x in (1e-12, np.nextafter(1e-12, 0.0)):
            matrix = np.array([[x, 2e-12j, 0], [-2e-12j, x, 0], [0, 0, 65536]])
            spectrum, rejected = check_bath([1j], -1j * matrix[None])
            np.testing.assert_equal(spectrum[0], x - 2e-12)
            np.testing.assert_equal(rejected, x < 1e-12)

    def test_strict_negative_threshold(self):
        # At z = i the scalar Pick value is exactly -Im(delta).
        for value in (1e-12, np.nextafter(1e-12, np.inf)):
            spectrum, rejected = check_bath([1j], [[[1j * value]]])
            np.testing.assert_equal(spectrum[0], -value)
            np.testing.assert_equal(rejected, value > 1e-12)

    def test_overflow_cannot_mask_a_violation(self):
        # An infinite denominator would turn a Pick value of -1e-8 into zero.
        with np.testing.assert_raises(FloatingPointError):
            check_bath([1e308j], [[[1e300j]]])

    def test_invalid_nodes(self):
        for z in ([], 1j, [[1j]], [0], [-1j], [1 + 1j], [np.nan], [complex(0, np.inf)]):
            with self.subTest(z=z), np.testing.assert_raises(ValueError):
                check_bath(z, np.zeros((np.size(z), 1, 1)))

    def test_invalid_samples(self):
        for shape in ((2,), (2, 1), (1, 2, 2), (2, 0, 0), (2, 1, 2)):
            with self.subTest(shape=shape), np.testing.assert_raises(ValueError):
                check_bath(Z, np.zeros(shape))
        for value in (np.nan, np.inf):
            with self.subTest(value=value), np.testing.assert_raises(ValueError):
                check_bath(Z, np.full((2, 1, 1), value))
