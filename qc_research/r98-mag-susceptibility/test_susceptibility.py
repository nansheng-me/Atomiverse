"""Check all nine response entries without imposing symmetry on either path."""

import math
import unittest

import numpy as np
from kubo import Kubo
from model import BETAS, CASES, MOMENTS, G, hamiltonian
from numpy.testing import assert_, assert_allclose, assert_raises
from pin import field_derivative
from scipy.linalg import eigh, expm_frechet

# Pair m with -m within both doublets. This unitary commutes with H0 at zero bias.
UNITARY = (np.eye(4) + 1j * np.fliplr(np.eye(4))) / np.sqrt(2)
ROTATED_MOMENTS = UNITARY.conj().T @ MOMENTS @ UNITARY


class TestSusceptibility(unittest.TestCase):
    def test_field_derivative(self):
        for d, b in CASES:
            h0 = hamiltonian(d, b)
            response = Kubo(h0, MOMENTS)
            for beta in BETAS:
                with self.subTest(d=d, b=b, beta=beta):
                    reference, change = field_derivative(h0, MOMENTS, beta)
                    assert_(np.isfinite(reference).all())
                    assert_(change <= 2e-9, f"Richardson change {change}")
                    chi = response.susceptibility(beta)
                    assert_(np.isfinite(chi).all())
                    assert_allclose(chi, reference, atol=2e-10, rtol=0)
                    assert_allclose(chi, chi.T, atol=2e-12, rtol=0)

    def test_biased_ground_state_limit(self):
        h0 = hamiltonian(0.6, 0.17)
        energies, states = eigh(h0)
        # At beta = 1e5 the first excited state has weight below exp(-25000).
        gaps = energies[1:] - energies[0]
        transitions = states[:, 0].conj() @ MOMENTS @ states[:, 1:]
        expected = 2 * ((transitions / gaps) @ transitions.conj().T).real
        chi = Kubo(h0, MOMENTS).susceptibility(1e5)
        assert_allclose(chi, expected, atol=2e-12, rtol=0)

    def test_single_precision_inputs(self):
        h0 = hamiltonian(0.6, 0.17).astype(np.complex64)
        moments = MOMENTS.astype(np.complex64)
        reference, change = field_derivative(h0.astype(np.complex128), moments.astype(np.complex128), 2.0)
        assert_(change <= 2e-9, f"Richardson change {change}")
        chi = Kubo(h0, moments).susceptibility(2.0)
        assert_allclose(chi, reference, atol=2e-10, rtol=0)

    def test_split_doublet_pin(self):
        # SciPy 1.18.1 expm, NumPy 2.6.0. pin.py line 5 of stdout, field chi.
        expected = [
            [4.43316361607777, 1.8813232756935072, -0.8370552218864535],
            [1.8813232756933385, 3.142864831556834, 0.23160562466768322],
            [-0.8370552218859418, 0.23160562466714543, 1.7758600838009604],
        ]
        h0 = hamiltonian(0.6, 0.0)
        chi = Kubo(h0, MOMENTS).susceptibility(2.0)
        assert_allclose(chi, expected, atol=2e-10, rtol=0)
        reference, _ = field_derivative(h0, MOMENTS, 2.0)
        assert_allclose(reference, expected, atol=2e-10, rtol=0)

    def test_zero_bias_spin_matrix_elements(self):
        for d, b in CASES:
            if b != 0:
                continue
            response = Kubo(hamiltonian(d, b), MOMENTS)
            for beta in BETAS:
                with self.subTest(d=d, beta=beta):
                    if d == 0:
                        expected = 5 * beta / 4 * (G @ G.T)
                    else:
                        gap = 2 * d
                        ratio = math.exp(-beta * gap)
                        p = 1 / (2 * (1 + ratio))
                        q = p * ratio
                        t = 2 * beta * p - 3 * p * math.expm1(-beta * gap) / gap
                        longitudinal = beta * (p + 9 * q) / 2
                        expected = G @ np.diag([t, t, longitudinal]) @ G.T
                    chi = response.susceptibility(beta)
                    assert_allclose(chi, expected, atol=2e-12, rtol=0)

    def test_complex_doublet_rotation(self):
        h0 = hamiltonian(0.6, 0.0)
        original = Kubo(h0, MOMENTS)
        mixed = Kubo(h0, ROTATED_MOMENTS)
        for beta in BETAS:
            with self.subTest(beta=beta):
                assert_allclose(
                    mixed.susceptibility(beta),
                    original.susceptibility(beta),
                    atol=2e-12,
                    rtol=0,
                )

    def test_low_temperature_doublets(self):
        # Mix states across the gap so diagonalization must rotate the moments back.
        u = np.kron(np.eye(2), [[1, 1], [1, -1]]) / np.sqrt(2)
        moments = u.T @ MOMENTS @ u
        moments = (moments + moments.conj().swapaxes(1, 2)) / 2
        # Zero-bias t and l from the spin matrix elements in the README at beta = 1e5.
        for d, transverse, longitudinal in (
            (1e-12, 125000.00499999975, 124999.99),
            (0.6, 100001.25, 25000.0),
        ):
            with self.subTest(d=d):
                h0 = hamiltonian(d, 0.0)
                expected = G @ np.diag([transverse, transverse, longitudinal]) @ G.T
                chi = Kubo(h0, MOMENTS).susceptibility(1e5)
                rotated = Kubo(h0, ROTATED_MOMENTS).susceptibility(1e5)
                mixed = Kubo(u.T @ h0 @ u, moments).susceptibility(1e5)
                for tensor in (chi, rotated, mixed):
                    assert_(np.isrealobj(tensor))
                    assert_allclose(tensor, expected, atol=2e-10, rtol=0)
                    assert_allclose(tensor, tensor.T, atol=2e-12, rtol=0)
                assert_allclose(rotated, chi, atol=2e-10, rtol=0)
                assert_allclose(mixed, chi, atol=2e-10, rtol=0)

    def test_low_temperature_weak_bias(self):
        beta = 1e5
        h0 = hamiltonian(0.0, 1e-6)
        chi = Kubo(h0, MOMENTS).susceptibility(beta)
        assert_(np.isrealobj(chi))
        assert_allclose(chi, chi.T, atol=2e-12, rtol=0)
        # Differentiate the normalized Gibbs matrix in the original spin basis.
        for j, moment in enumerate(MOMENTS):
            w, dw = expm_frechet(-beta * h0, beta * moment, method="blockEnlarge")
            drho = (dw - w * dw.trace() / w.trace()) / w.trace()
            expected = (drho @ MOMENTS).trace(axis1=1, axis2=2)
            assert_allclose(chi[:, j], expected, atol=2e-10, rtol=0)

    def test_nonhermitian_moment(self):
        moments = MOMENTS.copy()
        moments[0, 1, 0] += 0.2j
        with assert_raises(ArithmeticError):
            Kubo(hamiltonian(0.6, 0.0), moments).susceptibility(2.0)

    def test_diagonal_only_misses_transverse_response(self):
        beta = 2.0
        h0 = hamiltonian(0.0, 0.0)
        reference, _ = field_derivative(h0, MOMENTS, beta)
        chi = Kubo(h0, MOMENTS).susceptibility(beta)
        assert_allclose(chi, reference, atol=2e-10, rtol=0)
        assert_allclose(chi[0, 0], 3.925, atol=2e-12, rtol=0)

        diagonal = MOMENTS.diagonal(axis1=1, axis2=2).real
        wrong = beta / 4 * (diagonal @ diagonal.T)
        assert_allclose(wrong[0, 0], 0.1, atol=2e-12, rtol=0)
        assert_(abs(wrong[0, 0] - reference[0, 0]) > 3.0)
        with assert_raises(AssertionError):
            assert_allclose(wrong, reference, atol=2e-10, rtol=0)
