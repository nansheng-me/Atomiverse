"""Independent full-space PySCF and analytic CAS(2,2) parity reference."""

import json
import math
import platform

import numpy as np
import pyscf
import scipy
from pyscf.fci import direct_spin1

ATOL = 1e-12
PROJECTOR_ATOL = 1e-11


def reference():
    """Return the canonical Hamiltonian and checked roots in Hartree as JSON data."""
    h = np.diag([0.0, 0.25])
    eri = np.zeros((2, 2, 2, 2))
    eri[0, 0, 0, 0] = 1
    eri[1, 1, 1, 1] = 1.25
    eri[0, 0, 1, 1] = eri[1, 1, 0, 0] = 0.25
    for i, j in np.ndindex(2, 2):
        eri[i, 1 - i, j, 1 - j] = 0.125

    addresses, matrix = direct_spin1.pspace(h, eri, 2, (1, 1), np=4)
    np.testing.assert_array_equal(np.sort(addresses), np.arange(4))
    order = np.argsort(addresses)
    matrix = matrix[np.ix_(order, order)]
    parity = np.array([1, -1, -1, 1])
    symmetry = np.diag(parity)
    hermiticity = np.linalg.norm(matrix - matrix.T)
    commutator = np.linalg.norm(matrix @ symmetry - symmetry @ matrix)
    if not (hermiticity <= ATOL and commutator <= ATOL):
        raise AssertionError("Full Hamiltonian must be Hermitian and preserve parity")

    energies, vectors = np.linalg.eigh(matrix)
    even = np.linalg.norm(symmetry @ vectors - vectors, axis=0) <= ATOL
    if even.sum() != 2 or not np.all(np.diff(energies) > ATOL):
        raise AssertionError("Expected two even roots and a nondegenerate spectrum")
    index = np.flatnonzero(even)[0]
    energy, x = energies[index], vectors[:, index]
    a = 2 * h[0, 0] + eri[0, 0, 0, 0]
    b = 2 * h[1, 1] + eri[1, 1, 1, 1]
    k = eri[0, 1, 0, 1]
    lower = (a + b - math.hypot(a - b, 2 * k)) / 2

    w = np.array([0, 1, 1, 0]) / math.sqrt(2)
    odd_energy = h.trace() + eri[0, 0, 1, 1] + k
    errors = {
        "analytic_error_ha": abs(energy - lower),
        "residual_ha": np.linalg.norm(matrix @ x - energy * x),
        "odd_residual_ha": np.linalg.norm(matrix @ w - odd_energy * w),
        "normalization_error": abs(np.linalg.norm(x) - 1),
        "forbidden_norm": np.linalg.norm(x[parity == -1]),
        "odd_even_norm": np.linalg.norm(w[parity == 1]),
    }
    if not all(value <= ATOL for value in errors.values()):
        raise AssertionError(errors)
    return {
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pyscf": pyscf.__version__,
        },
        "h_ha": h.tolist(),
        "eri_ha": eri.tolist(),
        "core_ha": 0.0,
        "electrons": [1, 1],
        "orbital_parity": [1, -1],
        "determinants": list(np.ndindex(2, 2)),
        "parity": parity.tolist(),
        "matrix_ha": matrix.tolist(),
        "hermiticity_ha": hermiticity,
        "commutator_ha": commutator,
        "spectrum_ha": energies.tolist(),
        "energy_ha": energy,
        "analytic_ha": lower,
        "projector": np.outer(x, x).tolist(),
        "odd_seed": w.tolist(),
        "odd_energy_ha": odd_energy,
        "odd_forbidden_norm": np.linalg.norm(w[parity == -1]),
        "atol": ATOL,
        "projector_atol": PROJECTOR_ATOL,
        **errors,
    }


if __name__ == "__main__":
    print(json.dumps(reference(), allow_nan=False))
