#!/usr/bin/env python3
"""Exact parallel and crossed Raman projections for planar polarizations."""

import json
import operator
from fractions import Fraction

# Independent (xx, xy, yy) entries in the laboratory frame.
BLOCKS = {"2I": (2, 0, 2), "D": (1, 0, -1), "S": (0, 1, 0), "mixed": (2, 1, -1)}
DIRECTIONS = ((1, 0), (1, 1), (3, 4))


def reference(m, n):
    """Return exact (parallel, crossed) pairs per model for integer direction (m, n)."""
    m, n = operator.index(m), operator.index(n)
    mm, nn, mn = m * m, n * n, m * n
    norm2 = mm + nn
    if norm2 == 0:
        raise ValueError("Polarization requires a nonzero direction")

    result = {}
    for name, (a, b, d) in BLOCKS.items():
        parallel = Fraction(a * mm + 2 * b * mn + d * nn, norm2)
        crossed = Fraction(b * (mm - nn) + (d - a) * mn, norm2)
        result[name] = {
            "amplitude": (parallel, crossed),
            "intensity": (parallel * parallel, crossed * crossed),
        }
    return result


if __name__ == "__main__":
    pins = {f"{m},{n}": reference(m, n) for m, n in DIRECTIONS}
    print(json.dumps(pins, default=str, sort_keys=True))
