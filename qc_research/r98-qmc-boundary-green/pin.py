#!/usr/bin/env python3
"""Exact open-chain propagator and equilibrium flux at imaginary time ln(2)."""

import json
from fractions import Fraction
from itertools import combinations
from math import sumprod


def spectral_pin():
    """Resolve exp(-ln(2) H) into orthogonal projectors over the rationals."""
    h = ((2, -1, 0), (-1, 1, -1), (0, -1, 2))
    psi = (1, 2, 1)
    modes = ((0, psi), (2, (1, 0, -1)), (3, (1, -1, 1)))
    for energy, v in modes:
        if any(sumprod(row, v) != energy * x for row, x in zip(h, v, strict=True)):
            raise ValueError(f"Invalid eigenvector for energy {energy}")
    for (_, v), (_, w) in combinations(modes, 2):
        if sumprod(v, w) != 0:
            raise ValueError("Modes must be mutually orthogonal")

    sites = range(len(h))
    terms = [(Fraction(1, 2**e * sumprod(v, v)), v) for e, v in modes]
    k = [[sum(c * v[i] * v[j] for c, v in terms) for j in sites] for i in sites]
    g = [[k[i][j] * psi[j] / psi[i] for j in sites] for i in sites]
    norm = sumprod(psi, psi)
    pi = [Fraction(x * x, norm) for x in psi]
    flux = [[psi[i] * k[i][j] * psi[j] / norm for j in sites] for i in sites]
    for i in sites:
        if sum(g[i]) != 1:
            raise ValueError(f"Transition row {i} is not normalized")
        for j in sites:
            if not (pi[i] * g[i][j] == flux[i][j] == flux[j][i]):
                raise ValueError(f"Detailed balance failed at ({i}, {j})")
    return {
        "H": h,
        "tau": "ln(2)",
        "modes": modes,
        "psi": psi,
        "K": k,
        "G": g,
        "pi": pi,
        "F": flux,
    }


if __name__ == "__main__":
    print(json.dumps(spectral_pin(), default=str))
