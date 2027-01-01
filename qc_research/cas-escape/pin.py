"""Independent stationary angles and dense CAS(2,1) energies in Hartree."""

import json
from math import cos, pi, sin, sqrt

import numpy as np
from pyscf import ao2mo, fci


def reference(sigma: int) -> dict:
    """Check all five analytic energies with a fresh one-determinant FCI solve each."""
    if sigma not in (-1, 1):
        raise ValueError("sigma must be +1 or -1")
    h = np.diag([0.0, -1.0, 1.0])
    b = np.array([[0, sigma / 2, 0], [sigma / 2, 1, 0], [0, 0, 0]])
    eri = np.einsum("pq,rs->pqrs", b, b)

    def dense(theta, expected):
        column = np.array([[cos(theta)], [sin(theta)], [0.0]])
        energy, _ = fci.direct_spin1.kernel(
            column.T @ h @ column,
            ao2mo.incore.full(eri, column),
            norb=1,
            nelec=(1, 1),
            ci0=None,
            ecore=0.0,
            pspace_size=1,
            davidson_only=False,
        )
        np.testing.assert_allclose(energy, expected, atol=1e-12, rtol=0, equal_nan=False)
        return float(energy)

    seed = dense(0, 0)
    branches = []
    for sign in (1, -1):
        start = sign * pi / 10
        theta = sigma * pi / 8 if sign == sigma else -sigma * 3 * pi / 8
        branches.append(
            {
                "start": start,
                "start_energy": dense(start, -(((1 - cos(2 * start) - sigma * sin(2 * start)) / 2) ** 2)),
                "angle": theta,
                "energy": dense(theta, -((sqrt(2) - sign * sigma) ** 2) / 4),
            }
        )
    winner = branches[1 if sigma == 1 else 0]
    return {
        "sigma": sigma,
        "seed_energy": seed,
        "branches": branches,
        "angle": winner["angle"],
        "energy": winner["energy"],
        "drop": seed - winner["energy"],
    }


if __name__ == "__main__":
    print(json.dumps([reference(sigma) for sigma in (1, -1)], allow_nan=False))
