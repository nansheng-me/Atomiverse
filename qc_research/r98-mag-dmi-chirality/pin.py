"""Exact opposite-twist totals from the uniform bond dot product and area."""

from fractions import Fraction
from itertools import product


def totals(bonds, dmi, cosine, sine):
    """Return (CCW, CW) energies in meV at J = 5/2 meV per bond."""
    exchange = -Fraction(5, 2) * cosine
    odd = dmi * sine
    return bonds * (exchange + odd), bonds * (exchange - odd)


def pins():
    """Yield bond count, signed D, cos(q), sin(q), CCW and CW totals."""
    pitches = ((0, 1, 1), (3, 4, 5), (-5, 12, 13))
    for bonds, sign, (x, y, radius) in product((3, 7), (-1, 0, 1), pitches):
        dmi = Fraction(sign * 3, 8)
        cosine, sine = Fraction(x, radius), Fraction(y, radius)
        yield bonds, dmi, cosine, sine, *totals(bonds, dmi, cosine, sine)


if __name__ == "__main__":
    for row in pins():
        print(*row)
