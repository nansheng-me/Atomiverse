#!/usr/bin/env python3
"""Analytic plane-wave filling for four explicitly signed boundary conditions."""

import json
from itertools import product
from math import cos, fsum, tau


def reference(shape=(4, 3), electrons=8):
    """Enumerate all modes independently for each twist and return the closed-shell sums."""
    nx, ny = shape
    p = electrons // 2
    if electrons % 2 or not 0 < p < nx * ny:
        raise ValueError("expected a partially filled lattice with paired electrons")
    samples = []
    for ax, ay in ((1 / 8, 1 / 4), (-1 / 8, -1 / 4), (3 / 8, 3 / 8), (-3 / 8, -3 / 8)):
        ex = [2 - 2 * cos(tau * (i + ax) / nx) for i in range(nx)]
        ey = [2 - 2 * cos(tau * (j + ay) / ny) for j in range(ny)]
        levels = sorted((ex[i] + ey[j], i, j) for i, j in product(range(nx), range(ny)))
        gap = levels[p][0] - levels[p - 1][0]
        if gap <= 1e-10:
            raise ValueError("ambiguous analytic filling")
        samples.append(
            {
                "twist": (ax, ay),
                "weight": 0.25,
                "occupied": [(i, j) for _, i, j in levels[:p]],
                "gap": gap,
                "energy": 2 * fsum(e for e, _, _ in levels[:p]),
            }
        )
    return {"samples": samples, "mean": fsum(s["energy"] for s in samples) / 4}


if __name__ == "__main__":
    print(json.dumps(reference(), sort_keys=True, allow_nan=False))
