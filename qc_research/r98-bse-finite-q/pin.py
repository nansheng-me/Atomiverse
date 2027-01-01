"""Exact dense search for momentum-conserving pairs on a small centered mesh."""

import json
from fractions import Fraction
from itertools import product
from numbers import Integral, Rational
from operator import index

MESH = (3, 4, 2)
Q = (Fraction(1, 3), Fraction(-1, 4), Fraction(1, 2))


def centered_points(mesh):
    """List fractional reciprocal coordinates with the last axis fastest."""
    try:
        dims = tuple(mesh)
        if len(dims) != 3 or any(isinstance(n, bool) or not isinstance(n, Integral) for n in dims):
            raise ValueError("expected three integer extents")
        dims = tuple(map(index, dims))
    except TypeError as exc:
        raise ValueError("expected three integer extents") from exc
    if min(dims) <= 0:
        raise ValueError("mesh extents must be positive")
    axes = [[Fraction(2 * i + 1 - n, 2 * n) for i in range(n)] for n in dims]
    return list(product(*axes))


def exact_pairs(mesh, q):
    """Find the unique electron and reciprocal image of each hole using rational q."""
    try:
        q = tuple(q)
        if len(q) != 3 or any(isinstance(x, bool) or not isinstance(x, Rational) for x in q):
            raise ValueError("expected three rational transfer components")
        # Use integer indices to reject durations and avoid fixed-width arithmetic.
        q = tuple(Fraction(index(x.numerator), index(x.denominator)) for x in q)
    except TypeError as exc:
        raise ValueError("expected three rational transfer components") from exc
    points = centered_points(mesh)
    rows = []
    used = set()
    for h, hole in enumerate(points):
        matches = []
        for e, electron in enumerate(points):
            image = tuple(a + b - c for a, b, c in zip(hole, q, electron, strict=True))
            if all(x.denominator == 1 for x in image):
                matches.append((e, tuple(map(int, image))))
        if len(matches) != 1:
            raise ValueError(f"hole {h} has {len(matches)} matches")
        e, image = matches[0]
        if e in used:
            raise ValueError(f"electron {e} matched more than once")
        used.add(e)
        rows.append((h, e, image))
    return rows


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "mesh": MESH,
                "q": list(map(str, Q)),
                "grid": "centered half-step C",
                "pairs": exact_pairs(MESH, Q),
            }
        )
    )
