"""Exact doublet strengths from closure minus the isolated bright state."""

import json
from fractions import Fraction
from math import sumprod

EPS = (-0.3, 0.2, 0.2, 0.2)
G = (1, 2, 3)
DIPOLES = ((1, 0, 0), (0, 2, 0), (1, 1, 1))
DIRECTIONS = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1))
DELTA = Fraction(1, 2)
ATOL = 1e-12


def reference(p):
    """Return the dimensionless strength for the unit direction parallel to integer p."""
    b = tuple(sumprod(row, p) for row in DIPOLES)
    gg = sumprod(G, G)
    return 4 * DELTA * Fraction(sumprod(b, b) * gg - sumprod(b, G) ** 2, gg * sumprod(p, p))


if __name__ == "__main__":
    record = {
        "eps_Ha": EPS,
        "nocc": 1,
        "g": G,
        "B_0a_sqrt_Ha": [str(Fraction(x, 10)) for x in G],
        "dipoles_bohr": DIPOLES,
        "doublet_energy_Ha": str(DELTA),
        "directions": DIRECTIONS,
        "strengths_dimensionless": [str(reference(p)) for p in DIRECTIONS],
        "atol_Ha": ATOL,
        "atol_dimensionless": ATOL,
        "rtol": 0,
    }
    print(json.dumps(record, allow_nan=False))
