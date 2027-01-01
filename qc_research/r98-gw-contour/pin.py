"""Independent zero-broadening two-pole reference, in Hartree."""

import json
from fractions import Fraction

# Spin-summed 2 (pm|01)^2 D/Omega from fixtures/gw/test_gw.py:two_levels.
RESIDUES = (
    (Fraction(1, 48), Fraction(25, 192)),
    (Fraction(25, 192), Fraction(1, 12)),
)
FREQUENCIES = [0.0, 0.125, -0.125, 0.5, -0.5] + [
    pole + side * 2.0**-k for pole in (-2, 2) for side in (-1, 1) for k in (10, 20)
]


def direct(p, omega):
    """Round only the final rational sum for orbital p at a dyadic frequency."""
    w = Fraction(omega)
    occupied, empty = RESIDUES[p]
    return float(occupied / (w + 2) + empty / (w - 2))


if __name__ == "__main__":
    for p in range(2):
        for w in FREQUENCIES:
            print(json.dumps([p, w, direct(p, w)], allow_nan=False))
