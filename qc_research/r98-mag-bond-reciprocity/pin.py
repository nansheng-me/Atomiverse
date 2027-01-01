#!/usr/bin/env python3
"""Independent endpoint alignment and Cartesian spin-energy probes."""

import json
from operator import index

import numpy as np


def relation(first, second):
    """Try both pairings, allowing only one translation for both endpoints."""
    (i, a), (j, b) = first
    for name, ((k, c), (m, d)) in (("same", second), ("reverse", second[::-1])):
        if (i, j) == (k, m) and all(
            index(x) - index(y) == index(z) - index(w) for x, y, z, w in zip(a, c, b, d, strict=True)
        ):
            return name
    return "distinct"


def energies(symmetric, dm):
    """Evaluate u.S.v + D.(u cross v) for every ordered basis pair."""
    basis = np.eye(3)
    cross = np.cross(basis[:, None], basis[None, :])
    return np.dot(np.dot(basis, symmetric), basis.T) + np.dot(cross, dm)


if __name__ == "__main__":
    a, b = (3, -5, 2), (4, -7, 5)
    c, d = (10, 0, -1), (11, -2, 2)
    first = ((2, a), (7, b))
    image = ((2, a), (2, b))
    pairs = {
        "translated": (first, ((2, c), (7, d))),
        "swapped": (first, ((7, d), (2, c))),
        "swapped_labels": (first, ((7, a), (2, b))),
        "other_image": (first, ((2, c), (7, (11, -2, 3)))),
        "same_site": (image, ((2, d), (2, c))),
    }
    symmetric = np.array([[4, 1, -2], [1, 5, 3], [-2, 3, 6]])
    dm = np.array([0.5, -0.75, 1.25])
    forward = energies(symmetric, dm)
    reverse = energies(symmetric, -dm)
    print(
        json.dumps(
            {
                "pairs": pairs,
                "relations": {name: relation(*pair) for name, pair in pairs.items()},
                "symmetric": symmetric.tolist(),
                "dm": dm.tolist(),
                "forward": forward.tolist(),
                "reverse": reverse.tolist(),
                "residual": np.max(np.abs(reverse - forward.T)),
                "wrong_sign_residual": np.max(np.abs(energies(symmetric, dm) - forward.T)),
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
