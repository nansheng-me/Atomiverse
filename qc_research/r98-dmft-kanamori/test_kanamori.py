"""Atomic multiplets, symmetry generators and sign-sensitive regression checks."""

import unittest
from functools import reduce

import numpy as np
from kanamori import hamiltonian, sector_energies

CASES = ((4.0, 0.5), (3.7, 0.37), (4.0, 0.0))
ATOL = 1e-12


def generators():
    """Use Jordan-Wigner tensor products, with the least significant mode last."""
    parity = np.diag([1, -1])
    lower = np.array([[0, 1], [0, 0]])
    au, ad, bu, bd = (reduce(np.kron, [np.eye(2)] * (3 - i) + [lower] + [parity] * i) for i in range(4))
    up = au.T @ au + bu.T @ bu
    down = ad.T @ ad + bd.T @ bd
    raise_spin = au.T @ ad + bu.T @ bd
    hop = au.T @ bu + ad.T @ bd
    return {
        "N": up + down,
        "Sz": (up - down) / 2,
        "S+": raise_spin,
        "S-": raise_spin.T,
        "orbital": hop - hop.T,
    }


def assert_commutes(h, op):
    np.testing.assert_allclose(h @ op - op @ h, 0, rtol=0, atol=ATOL)


class KanamoriTest(unittest.TestCase):
    def test_pyscf_pin(self):
        # PySCF 2.15.1, pin.py cases[0], levels_by_N[2], flip_9_6 and pair_3_12.
        h = hamiltonian(4.0, 0.5)
        np.testing.assert_allclose(sector_energies(h)[2], [2.5, 2.5, 2.5, 3.5, 3.5, 4.5], rtol=0, atol=ATOL)
        np.testing.assert_allclose([h[9, 6], h[3, 12]], [-0.5, 0.5], rtol=0, atol=ATOL)

    def test_all_particle_sectors(self):
        for u, j in CASES:
            expected = (
                [0],
                [0] * 4,
                [u - 3 * j] * 3 + [u - j] * 2 + [u + j],
                [3 * u - 5 * j] * 4,
                [6 * u - 10 * j],
            )
            energies = sector_energies(hamiltonian(u, j))
            np.testing.assert_array_equal([len(e) for e in energies], [1, 4, 6, 4, 1])
            for n, levels in enumerate(energies):
                with self.subTest(u=u, j=j, n=n):
                    np.testing.assert_allclose(levels, expected[n], rtol=0, atol=ATOL)

    def test_symmetries(self):
        ops = generators()
        for u, j in CASES:
            h = hamiltonian(u, j)
            np.testing.assert_array_equal(h.shape, (16, 16))
            np.testing.assert_allclose(h - h.T.conj(), 0, rtol=0, atol=ATOL)
            for name, op in ops.items():
                with self.subTest(u=u, j=j, generator=name):
                    assert_commutes(h, op)

    def test_two_electron_multiplets(self):
        ops = generators()
        sz = ops["Sz"]
        spin_squared = sz @ sz + sz + ops["S-"] @ ops["S+"]
        ket = np.eye(16)
        states = np.column_stack(
            (
                ket[5],
                ket[10],
                (ket[9] + ket[6]) / np.sqrt(2),
                (ket[9] - ket[6]) / np.sqrt(2),
                (ket[3] - ket[12]) / np.sqrt(2),
                (ket[3] + ket[12]) / np.sqrt(2),
            )
        )
        np.testing.assert_allclose(spin_squared @ states - states * [2, 2, 2, 0, 0, 0], 0, rtol=0, atol=ATOL)
        for u, j in CASES:
            energies = [u - 3 * j] * 3 + [u - j] * 2 + [u + j]
            with self.subTest(u=u, j=j):
                residual = hamiltonian(u, j) @ states - states * energies
                np.testing.assert_allclose(residual, 0, rtol=0, atol=ATOL)

    def test_sign_reversals_break_symmetry_despite_equal_spectra(self):
        ops = generators()
        for row, col, name in ((9, 6, "S+"), (3, 12, "orbital")):
            with self.subTest(generator=name):
                h = hamiltonian(4.0, 0.5)
                before = np.linalg.eigvalsh(h)
                h[row, col] *= -1
                h[col, row] *= -1
                np.testing.assert_allclose(h, h.T.conj(), rtol=0, atol=ATOL)
                np.testing.assert_allclose(np.linalg.eigvalsh(h), before, rtol=0, atol=ATOL)
                op = ops[name]
                with np.testing.assert_raises(AssertionError):
                    assert_commutes(h, op)
