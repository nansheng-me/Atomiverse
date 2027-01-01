"""Finite-bath regression against scalar poles, including causality controls."""

import unittest

import numpy as np
from bath import Bath
from numpy.testing import assert_allclose, assert_array_equal
from pin import BAD, ENERGIES, PROBES, A, B, largest_imaginary_eigenvalue, pole_sum

H = ((0.25, 0.125), (0.125, -0.5))
ATOL = 1e-12


class TestBath(unittest.TestCase):
    def setUp(self):
        self.bath = Bath(ENERGIES, (A, B))

    def test_complex_hybridization(self):
        reference = [pole_sum(ENERGIES, (A, B), z=z) for z in PROBES]
        # Scalar evaluation of A/(1+i) + B/(-2+i), in eV.
        at_i = [[-0.3 - 0.9j, -0.9 - 0.7j], [0.1 + 0.3j, 0.1 - 0.7j]]
        assert_allclose(reference[0], at_i, atol=ATOL, rtol=0)
        np.testing.assert_equal(self.bath.rank, 3)
        assert_allclose(self.bath.hybridization(PROBES), reference, atol=ATOL, rtol=0)

    def test_projected_resolvent(self):
        reference = [pole_sum(ENERGIES, (A, B), z=z) for z in PROBES]
        delta = self.bath.projected_hybridization(PROBES, H)
        assert_allclose(delta, reference, atol=ATOL, rtol=0)

    def test_projected_rank_one_high_frequency(self):
        residues = [[[1, 1], [1, 1]]]
        probes = (15000j, 1e9j)
        delta = Bath([0], residues).projected_hybridization(probes, np.zeros((2, 2)))
        for z, matrix in zip(probes, delta, strict=True):
            with self.subTest(z=z):
                np.testing.assert_equal(largest_imaginary_eigenvalue(matrix) <= ATOL, True)
                assert_allclose(matrix, pole_sum([0], residues, z=z), atol=ATOL, rtol=0)

    def test_high_frequency_moments(self):
        reference = [pole_sum(ENERGIES, (A, B), k=k) for k in range(3)]
        assert_allclose(self.bath.moments(), reference, atol=ATOL, rtol=0)

    def test_causality_and_reflection(self):
        for delta in (self.bath.hybridization(PROBES), self.bath.projected_hybridization(PROBES, H)):
            assert_allclose(delta[3], delta[1].conj().T, atol=ATOL, rtol=0)
            imag = (delta - delta.conj().swapaxes(-2, -1)) / (2j)
            signed = np.sign(np.imag(PROBES))[:, None, None] * imag
            np.testing.assert_equal(np.linalg.eigvalsh(signed).max() <= ATOL, True)
            # Keep the upper probe's sign while feeding the conjugate argument.
            np.testing.assert_array_less(np.linalg.eigvalsh(imag[1]).max(), -ATOL)
            np.testing.assert_array_less(ATOL, np.linalg.eigvalsh(imag[3]).min())

    def test_indefinite_residue_breaks_causality(self):
        with np.testing.assert_raises_regex(ValueError, "positive semidefinite"):
            Bath(ENERGIES, (BAD, B))
        raw = np.array(pole_sum(ENERGIES, (BAD, B), z=PROBES[2]))
        maximum = np.linalg.eigvalsh((raw - raw.conj().T) / (2j))[-1]
        np.testing.assert_array_less(3.0, maximum)
        assert_allclose(maximum, largest_imaginary_eigenvalue(raw), atol=ATOL, rtol=0)

    def test_zero_and_deficient_blocks(self):
        zero = np.zeros((2, 2))
        empty = Bath([0], [zero])
        np.testing.assert_equal(empty.rank, 0)
        assert_array_equal(empty.moments(), np.zeros((3, 2, 2)))
        assert_array_equal(empty.hybridization(PROBES), np.zeros((4, 2, 2)))
        assert_array_equal(empty.projected_hybridization(PROBES, H), np.zeros((4, 2, 2)))
        one = Bath(ENERGIES, (A, zero))
        np.testing.assert_equal(one.rank, 1)
        assert_allclose(one.hybridization([1j]), [np.array(A) / (1 + 1j)], atol=ATOL, rtol=0)

    def test_cutoff_scales_with_residue(self):
        for scale in (0.25, 1024.0):
            tol = 64 * np.finfo(float).eps * max(1.0, scale)
            for small in (-tol, tol):
                np.testing.assert_equal(Bath([0], [np.diag([scale, small])]).rank, 1)
            np.testing.assert_equal(Bath([0], [np.diag([scale, 2 * tol])]).rank, 2)
            with np.testing.assert_raises_regex(ValueError, "positive semidefinite"):
                Bath([0], [np.diag([scale, -2 * tol])])

    def test_nonhermitian_input(self):
        # The lower triangle alone would pass a Hermitian eigensolver.
        asymmetric = [[1, 2j], [1j, 1]]
        with np.testing.assert_raises_regex(ValueError, "Hermitian"):
            Bath([0], [asymmetric])
        with np.testing.assert_raises_regex(ValueError, "Hermitian"):
            self.bath.projected_hybridization(PROBES, asymmetric)

    def test_invalid_poles(self):
        for energies, blocks in (
            ([], []),
            ([1j], [A]),
            (np.array([np.complex128(1j)], dtype=object), [A]),
            ([np.inf], [A]),
            ([[1]], [B]),
            ([1], [A, B]),
            ([1], [[1, 2]]),
            ([1], [[[1, 2]]]),
            ([1], [[[np.nan]]]),
            ([1], np.empty((1, 0, 0))),
        ):
            with self.subTest(energies=energies, blocks=blocks), np.testing.assert_raises(ValueError):
                Bath(energies, blocks)

    def test_invalid_frequencies(self):
        for z in ([], 1j, [[1j]], [1j, 1], [np.nan + 1j], [complex(0, np.inf)]):
            with self.subTest(z=z), np.testing.assert_raises(ValueError):
                self.bath.hybridization(z)

    def test_invalid_impurity(self):
        for h in ([[1]], [[0, 0], [0, np.nan]]):
            with self.subTest(h=h), np.testing.assert_raises(ValueError):
                self.bath.projected_hybridization(PROBES, h)

    def test_batched_grid_with_repeated_energies(self):
        # A rank-one three-orbital residue repeated at the same pole.
        vector = np.array([1, 2j, -1j])
        block = np.outer(vector, vector.conj())
        poles = 64
        bath = Bath(np.full(poles, 0.25), np.broadcast_to(block / poles, (poles, 3, 3)))
        grid = 1j * np.linspace(0.5, 5.0, 3001)
        expected = block / (grid[:, None, None] - 0.25)
        assert_allclose(bath.hybridization(grid), expected, atol=ATOL, rtol=0)
