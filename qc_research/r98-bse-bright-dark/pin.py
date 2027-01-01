"""Exact directional strengths from transition labels alone, in atomic units."""

from fractions import Fraction
from itertools import product
from math import sumprod

ENERGIES_16 = (-6, -4, 3, 5, 10)
DIPOLES_4 = ((2, 1, -1), (1, 2, 0), (0, 4, 0), (0, 0, 2), (2, 1, -1), (-1, 1, 3))
DIRECTIONS = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 2))
OMEGA = Fraction(1, 2)


def reference():
    """Select the doublet by its shifted gap and sum squared scalar projections."""
    active = [
        row
        for row, (i, a) in enumerate(product(range(2), range(2, 5)))
        if Fraction(ENERGIES_16[a] - ENERGIES_16[i] - 1, 16) == OMEGA
    ]
    strengths = [
        4 * OMEGA * Fraction(sum(sumprod(DIPOLES_4[row], u) ** 2 for row in active), 16 * sumprod(u, u))
        for u in DIRECTIONS
    ]
    return active, strengths


if __name__ == "__main__":
    rows, totals = reference()
    print(rows, [str(value) for value in totals])
    print("isotropic", sum(totals[:3]) / 3)
