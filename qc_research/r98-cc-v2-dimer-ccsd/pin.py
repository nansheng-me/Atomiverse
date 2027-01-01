#!/usr/bin/env python3
"""Emit independent site-basis exact diagonalization pins as JSON Lines."""

import json
from itertools import product

import numpy as np
import pyscf
from pyscf.fci import addons, direct_spin1

HOPPINGS = (1.0, 0.7)
RATIOS = (0.0, 1e-6, -1e-6, 1.0, -1.0, 4.0, -4.0, 16.0, -16.0)
ORBITALS = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)


def extract(vector, energy_over_t):
    """Read connected amplitudes from an even singlet in alpha-major order."""
    ci = addons.transform_ci(vector, (1, 1), ORBITALS)
    np.testing.assert_allclose(ci, ci.T, rtol=0, atol=1e-12)
    np.testing.assert_allclose([ci[1, 0], ci[0, 1]], 0.0, rtol=0, atol=1e-12)
    if abs(ci[0, 0]) <= np.sqrt(np.finfo(float).eps):
        raise ValueError("insufficient bonding-pair overlap for intermediate normalization")
    ci /= ci[0, 0]
    alpha, beta = ci[1, 0], ci[0, 1]
    return {
        "energy_over_t": energy_over_t,
        "s_alpha": alpha,
        "s_beta": beta,
        "d": ci[1, 1] - alpha * beta,
    }


def reference(t, x):
    """Diagonalize the full one-alpha, one-beta sector at U = x t."""
    h = np.array([[0.0, -t], [-t, 0.0]])
    eri = np.zeros((2, 2, 2, 2))
    eri[0, 0, 0, 0] = eri[1, 1, 1, 1] = x * t
    addresses, matrix = direct_spin1.pspace(h, eri, 2, (1, 1), np=4)
    np.testing.assert_array_equal(addresses, np.arange(4))
    energies, vectors = np.linalg.eigh(matrix)
    record = {
        "t": t,
        "U": x * t,
        "x": x,
        "pyscf": pyscf.__version__,
        "numpy": np.__version__,
        "ground": extract(vectors[:, 0], energies[0] / t),
    }
    if abs(x) == 4.0:
        record["upper"] = extract(vectors[:, -1], energies[-1] / t)
    return record


if __name__ == "__main__":
    for hopping, ratio in product(HOPPINGS, RATIOS):
        print(json.dumps(reference(hopping, ratio), allow_nan=False, sort_keys=True))
