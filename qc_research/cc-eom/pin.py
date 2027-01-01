"""Exact spectral projectors of the two-coordinate IP-EOM model."""

import json
from fractions import Fraction
from math import isqrt, sumprod


def reference():
    """Return J (Ha), both roots (Ha) and dimensionless projectors as fractions."""
    scaled = ((2, 1), (2, 3))
    (a, b), (c, d) = scaled
    trace = a + d
    discriminant = trace**2 - 4 * (a * d - b * c)
    if discriminant <= 0 or isqrt(discriminant) ** 2 != discriminant:
        raise ValueError("4J must have a positive square discriminant")

    matrix = [[Fraction(x, 4) for x in row] for row in scaled]
    roots = [Fraction(trace + sign * isqrt(discriminant), 8) for sign in (-1, 1)]
    projectors = []
    for root, other in zip(roots, reversed(roots), strict=True):
        projector = [
            [(x - other * (i == j)) / (root - other) for j, x in enumerate(row)] for i, row in enumerate(matrix)
        ]
        columns = list(zip(*projector, strict=True))
        squared = [[sumprod(row, col) for col in columns] for row in projector]
        if squared != projector:
            raise ArithmeticError("projector is not idempotent")
        projectors.append(projector)
    if any(sum(p[i][j] for p in projectors) != (i == j) for i in range(2) for j in range(2)):
        raise ArithmeticError("projectors do not sum to the identity")
    return matrix, roots, projectors


if __name__ == "__main__":
    matrix, roots, projectors = reference()
    print(json.dumps({"jacobian_ha": matrix, "roots_ha": roots, "projectors": projectors}, default=str))
