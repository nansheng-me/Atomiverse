#!/usr/bin/env python3
"""Independent dense RI-MP2 reference for the auxiliary cutoff scan (Hartree)."""

import json
import math
from itertools import product

import numpy as np
from scipy.linalg import hadamard, pinvh

Q = hadamard(4) / 2
SPECTRUM = np.array([4, 65 / 65536, 63 / 65536, 0])
METRIC = (Q * SPECTRUM) @ Q.T
C = np.array([[1, 2, -1, 0], [2, -1, 1, 0], [-1, 1, 2, 0], [1, 1, -2, 0]]) / [8, 512, 512, 1]
ROWS = C @ Q.T
OCC = np.array([-1.0, -0.5])
VIR = np.array([0.25, 0.75])
CUTOFFS = (62 / 65536, 64 / 65536, 66 / 65536)
PERTURBATIONS = {
    name: np.outer([1, -2, 3, 1], Q[:, mode]) / scale
    for name, mode, scale in (("null", 3, 16), ("discarded", 2, 512), ("retained", 1, 512))
}


def dense_reference(metric, rows, occupied, virtual, cutoff):
    """Return rank, dense pair integrals and ordered spin-summed correlation energy."""
    inverse, rank = pinvh(metric, atol=cutoff, rtol=0, return_rank=True)
    gram = rows @ inverse @ rows.T
    o, v = len(occupied), len(virtual)
    integrals = gram.reshape(o, v, o, v)
    energy = math.fsum(
        integrals[i, a, j, b]
        * (2 * integrals[i, a, j, b] - integrals[i, b, j, a])
        / (occupied[i] + occupied[j] - virtual[a] - virtual[b])
        for i, j, a, b in product(range(o), range(o), range(v), range(v))
    )
    return rank, gram, energy


if __name__ == "__main__":
    cases = [("base", cutoff, ROWS) for cutoff in CUTOFFS]
    cases.extend((name, CUTOFFS[1], ROWS + delta) for name, delta in PERTURBATIONS.items())
    results = []
    for name, cutoff, rows in cases:
        rank, _, energy = dense_reference(METRIC, rows, OCC, VIR, cutoff)
        results.append({"case": name, "cutoff_ha": cutoff, "rank": rank, "energy_ha": energy})
    print(json.dumps({"cases": results}, allow_nan=False))
