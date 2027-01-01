"""Exact monomer roots and a dense, independent dimer reference in Hartree."""

import json
from math import hypot, isfinite
from numbers import Real

import numpy as np

A = (0.75, 0.50)
B = (1.20, -0.45)
ENERGY_ATOL = 1e-11
ORACLE_ATOL = 1e-13
CONTROL_FLOOR = 1e-6


def _fragment(gap, coupling):
    if not (isinstance(gap, Real) and isinstance(coupling, Real)):
        raise ValueError("Expected real gap and coupling in Ha")
    gap, coupling = float(gap), float(coupling)
    if not (isfinite(gap) and gap > 0 and isfinite(coupling)):
        raise ValueError("Expected a finite positive gap and finite coupling in Ha")
    return gap, coupling


def monomer(gap, coupling):
    """Lower root of E² - gap E - coupling² = 0 for a positive gap."""
    gap, coupling = _fragment(gap, coupling)
    return -2 * coupling**2 / (gap + hypot(gap, 2 * coupling))


def dimer_hamiltonian(a, b):
    """Kronecker sum in the ordered basis 00, 01, 10, 11."""
    da, va = _fragment(*a)
    db, vb = _fragment(*b)
    identity = np.eye(2)
    return np.kron([[0, va], [va, da]], identity) + np.kron(identity, [[0, vb], [vb, db]])


def reference(a, b):
    """Return exact energies of A, B and AB, diagonalizing AB independently."""
    return monomer(*a), monomer(*b), float(np.linalg.eigvalsh(dimer_hamiltonian(a, b))[0])


if __name__ == "__main__":
    ea, eb, eab = reference(A, B)
    print(
        json.dumps(
            {
                "numpy": np.__version__,
                "units": "Ha",
                "gap_coupling": {"A": A, "B": B},
                "energies": {"A": ea, "B": eb, "AB": eab},
                "defect": eab - ea - eb,
                "energy_atol": ENERGY_ATOL,
                "oracle_atol": ORACLE_ATOL,
                "control_floor": CONTROL_FLOOR,
                "rtol": 0,
            },
            allow_nan=False,
        )
    )
