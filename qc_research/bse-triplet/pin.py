"""Closed-form static Γ TDA-BSE reference for three orthogonal transition densities."""

import json

import numpy as np

STRENGTHS = (0.05, 0.07)
ATOL = 1e-12


def reference(strength):
    """Return the real factors, spatial roots and triplet cluster data at λ = strength."""
    gap = 0.5
    r = np.ones(3)
    s = np.array([1.0, -1.0, 0.0])
    t = np.array([1.0, 1.0, -2.0])
    factors = np.zeros((3, 4, 4))
    factors[:, 0, 1:] = factors[:, 1:, 0] = [0.04 * r, strength * s, 0.02 * t]
    factors[0, 0, 0] = 0.2
    rr = np.outer(r, r)
    factors[0, 1:, 1:] = 0.30 * np.eye(3) + 0.02 * rr

    # Only the r factor couples the occupied and virtual diagonal blocks.
    c = 0.2 / (1 + 4 * 0.04**2 * 3 / gap)
    low, high = gap - 0.36 * c, gap - 0.30 * c
    along_r = rr / 3
    return {
        "lambda": strength,
        "units": {"energy": "Ha", "factors": "sqrt(Ha)", "projectors": "dimensionless"},
        "eps": [0.0, gap, gap, gap],
        "nocc": 1,
        "factors": factors.tolist(),
        "triplet": [low, high, high],
        "singlet": sorted([low + 6 * 0.04**2, high + 4 * strength**2, high + 12 * 0.02**2]),
        "spatial_ranks": [1, 2],
        "spin_ranks": [3, 6],
        "projectors": [along_r.tolist(), (np.eye(3) - along_r).tolist()],
        "atol_Ha": ATOL,
        "atol_dimensionless": ATOL,
        "rtol": 0,
    }


if __name__ == "__main__":
    for strength in STRENGTHS:
        print(json.dumps(reference(strength), allow_nan=False))
