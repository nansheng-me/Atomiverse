#!/usr/bin/env python3
"""Closed-form CAS(2,2) singlets and an exhaustive PySCF overlap reference."""

import json
from itertools import pairwise, permutations
from math import atan, atan2, copysign, cos, hypot, nextafter, sin, sqrt, sumprod

import numpy as np
import pyscf
from pyscf.fci.addons import overlap

FINE = [-2, -1, -0.25, 0, 0.25, 1, 2]
GAP = 1e-6


def ci(vector):
    a, b, d = vector
    return np.array([[a, d / sqrt(2)], [d / sqrt(2), b]])


def _states(x, g):
    """Return analytic energies and singlets together in ascending energy order."""
    phi = atan(x / 8)
    theta = atan2(1, x) / 2
    c, s = cos(phi), sin(phi)
    h, k = cos(theta), sin(theta)
    energy = g * hypot(1, x)
    return sorted([(-energy, (k * c, -h, k * s)), (energy, (h * c, k, h * s)), (1.0, (-s, 0, c))])


def _initial_anchor(root):
    """Break ties between equal or adjacent magnitudes in basis order."""
    threshold = nextafter(max(map(abs, root)), 0.0)
    return next(a for a in root if abs(a) >= threshold)


def isolated(grid, g=0.05):
    """Enumerate every mapping from previous labels to current energy ranks."""
    frames = []
    previous = None
    for x in grid:
        levels, roots = zip(*_states(x, g), strict=True)
        frame = {}
        if previous is None:
            order = (0, 1, 2)
            anchors = [_initial_anchor(root) for root in roots]
        else:
            current = [ci(root) for root in roots]
            matrix = [[float(overlap(a, b, 2, (1, 1), s=None)) for b in current] for a in previous]
            scores = sorted((sum(matrix[i][j] ** 2 for i, j in enumerate(p)), p) for p in permutations(range(3)))
            score, order = scores[-1]
            anchors = [matrix[i][j] for i, j in enumerate(order)]
            frame.update(signed_matrix=matrix, overlaps=list(map(abs, anchors)), margin=score - scores[-2][0])
        aligned = [[copysign(1, sign) * a for a in roots[j]] for j, sign in zip(order, anchors, strict=True)]
        previous = [ci(root) for root in aligned]
        frame.update(indices=order, energies=[levels[j] for j in order], vectors=aligned)
        frames.append(frame)
    return {"grid": grid, "g": g, "frames": frames}


def clustered(grid, g=1e-7):
    """Use the root outside the persistent energy pair as its analytic normal."""
    start = None
    spectrum = []
    normals = []
    for x in grid:
        levels, roots = zip(*_states(x, g), strict=True)
        pairs = [i for i, (a, b) in enumerate(pairwise(levels)) if b - a < GAP]
        if len(pairs) != 1 or (start is not None and start != pairs[0]):
            raise ValueError("Expected one persistent pair at fixed energy ranks")
        start = pairs[0]
        spectrum.append(list(levels[start : start + 2]))
        normal = roots[2 if start == 0 else 0]
        anchor = sumprod(normals[-1], normal) if normals else _initial_anchor(normal)
        if abs(anchor) <= 3 * len(normal) * np.finfo(float).eps:
            raise ValueError("Zero spectator overlap leaves the sign undetermined")
        normals.append(tuple(copysign(1, anchor) * a for a in normal))
    return {
        "grid": grid,
        "g": g,
        "spectrum": spectrum,
        "spectators": normals,
        "projectors": [[[int(i == j) - a * b for j, b in enumerate(n)] for i, a in enumerate(n)] for n in normals],
        "traces": [1 + sumprod(a, b) ** 2 for a, b in pairwise(normals)],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "pyscf": pyscf.__version__,
                "units": "Hartree, dimensionless x",
                "basis": ["double 0", "double 1", "open-shell singlet"],
                "gauge": "first largest component by magnitude positive (one-ulp ties), then positive matched overlaps",
                "indices": "zero-based energy ranks in label order, one vector per label",
                "atol": 1e-12,
                "rtol": 0,
                "gap": GAP,
                "fine": isolated(FINE),
                "crossing_start": isolated([0, -1, 0, 1]),
                "coarse": isolated([-2, 2]),
                "rank_change": isolated([19, 21]),
                "pair": clustered(FINE),
                "wide_pair": clustered([10, -10, 10], 1e-8),
                "upper_pair": clustered([19.97498, 19.97499, -19.97499], 0.05),
            },
            allow_nan=False,
        )
    )
