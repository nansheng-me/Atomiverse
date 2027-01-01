"""Exact scalar reference for the two-electron Hubbard dimer, in Hartree."""

import json
from fractions import Fraction


def residual(a, b, d):
    """Project exp(-T) H (1, a, b, d + ab) in the site basis."""
    k, delta, u = Fraction(-1, 2), Fraction(3, 4), Fraction(2)
    c = d + a * b
    y0 = u + k * (a + b)
    ya = delta * a + k * (1 + c)
    yb = delta * b + k * (1 + c)
    yd = (2 * delta + u) * c + k * (a + b)
    return ya - a * y0, yb - b * y0, yd - b * ya - a * yb + (a * b - d) * y0


def jacobian(t):
    """Extract linear coefficients exactly from polynomials of degree at most two."""
    columns = []
    for j in range(3):
        plus, minus = list(t), list(t)
        plus[j] += 1
        minus[j] -= 1
        columns.append(tuple((p - m) / 2 for p, m in zip(residual(*plus), residual(*minus), strict=True)))
    return tuple(zip(*columns, strict=True))


def reference():
    """Evaluate the pinned right, transpose and bilinear contractions as fractions."""
    matrix = jacobian((Fraction(1, 8), Fraction(-1, 4), Fraction(1, 8)))
    v = (Fraction(1, 4), Fraction(-1, 2), Fraction(3, 4))
    left = (Fraction(-3, 4), Fraction(1, 4), Fraction(1, 2))
    right_action = tuple(sum(row[j] * v[j] for j in range(3)) for row in matrix)
    left_action = tuple(sum(left[i] * matrix[i][j] for i in range(3)) for j in range(3))
    scalar = sum(left[i] * right_action[i] for i in range(3))
    return {"J": matrix, "Jv": right_action, "JTlambda": left_action, "bilinear": scalar}


if __name__ == "__main__":
    print(json.dumps(reference(), default=str))
