"""Independent exact search for k + q modulo reciprocal lattice vectors."""

import json
from fractions import Fraction
from itertools import product

GAMMA = ("0", "0", "0")
SHIFT = ("-1/6", "1/4", "1/8")
CASES = (
    ((1, 1, 1), GAMMA, (0, 0, 0)),
    ((1, 1, 1), SHIFT, (-2, 1, 3)),
    ((2, 3, 1), GAMMA, (0, 1, 0)),
    ((2, 3, 1), SHIFT, (0, -1, 0)),
    ((2, 3, 1), SHIFT, (1, -1, 2)),
    ((3, 2, 4), GAMMA, (0, 1, -2)),
    ((3, 2, 4), SHIFT, (3, -2, 4)),
    ((3, 2, 4), SHIFT, (-7, 5, -10)),
)


def exact_map(mesh, origin, q_steps):
    """Enumerate all targets in input order and require a unique integer residual."""
    axes = [[Fraction(o) + Fraction(i, n) for i in range(n)] for n, o in zip(mesh, origin, strict=True)]
    points = list(product(*axes))
    q = [Fraction(t, n) for t, n in zip(q_steps, mesh, strict=True)]
    destinations, wraps = [], []
    for source in points:
        shifted = [k + dq for k, dq in zip(source, q, strict=True)]
        matches = []
        for index, target in enumerate(points):
            delta = [x - y for x, y in zip(shifted, target, strict=True)]
            if all(d.denominator == 1 for d in delta):
                matches.append((index, [d.numerator for d in delta]))
        ((destination, wrap),) = matches
        destinations.append(destination)
        wraps.append(wrap)
    return destinations, wraps


if __name__ == "__main__":
    for mesh, origin, q_steps in CASES:
        destinations, wraps = exact_map(mesh, origin, q_steps)
        record = {"mesh": mesh, "origin": origin, "q_steps": q_steps, "destinations": destinations, "G": wraps}
        print(json.dumps(record))
