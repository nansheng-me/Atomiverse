"""Offline full-space and analytic references for the disconnected Hubbard dimer."""

import json
import math

import numpy as np
import pyscf
from pyscf.fci import direct_spin1

NELEC = (1, 1)
EPSILON = -0.25
T = 1.0
U = 1.0
DENSE_ATOL = 1e-12
SELECTED_ATOL = 1e-10


def integrals():
    """Return the one-body matrix and chemist's ERIs in Hartree, isolated orbital first."""
    h = np.zeros((3, 3))
    h[0, 0] = EPSILON
    h[1, 2] = h[2, 1] = -T
    eri = np.zeros((3,) * 4)
    eri[1, 1, 1, 1] = eri[2, 2, 2, 2] = U
    return h, eri


def analytic_ground():
    """Minimize over two, one and zero electrons on the isolated orbital."""
    dimer = (U - math.sqrt(U**2 + 16 * T**2)) / 2
    return min(2 * EPSILON, EPSILON - T, dimer)


def dense_reference(h, eri):
    """Return the full alpha-major Hamiltonian, minimum energy and residual norm."""
    norb = len(h)
    size = norb**2  # One electron per spin.
    addresses, matrix = direct_spin1.pspace(h, eri, norb, NELEC, np=size)
    np.testing.assert_array_equal(addresses, np.arange(size))
    np.testing.assert_array_equal(matrix, matrix.T)

    levels, vectors = np.linalg.eigh(matrix)
    energy, vector = levels[0], vectors[:, 0]
    residual = np.linalg.norm(matrix @ vector - energy * vector)
    np.testing.assert_allclose(
        [energy, np.linalg.norm(vector), residual],
        [analytic_ground(), 1.0, 0.0],
        rtol=0,
        atol=DENSE_ATOL,
        equal_nan=False,
    )
    return matrix, energy, residual


if __name__ == "__main__":
    h, eri = integrals()
    _, ground, residual_norm = dense_reference(h, eri)
    record = {
        "feature": "cas-seed",
        "backend": "cpu",
        "pyscf": pyscf.__version__,
        "numpy": np.__version__,
        "norb": len(h),
        "nelec": NELEC,
        "units": "Ha",
        "epsilon": EPSILON,
        "t": T,
        "U": U,
        "ecore": 0.0,
        "dense_ground": ground,
        "analytic_ground": analytic_ground(),
        "dense_residual": residual_norm,
        "dense_atol": DENSE_ATOL,
        "selected_atol": SELECTED_ATOL,
        "rtol": 0,
    }
    print(json.dumps(record, allow_nan=False))
