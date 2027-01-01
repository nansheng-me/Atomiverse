"""Exact real-axis pin from qc_research/fixtures/gw/test_gw.py, TestGW.test_two_levels.

For energies ±1/2 Ha, D = 1 Ha and K = 5/16 Ha, the screened pole
is 3/2 Ha. The two self-energy poles are at ±2 Ha with factor 4/3.
Use the (pm|01) rows from two_levels and the off-shell probe 1/8 Ha.
"""

from fractions import Fraction


def exact_sigma_c():
    """Return the two orbital self-energies as exact fractions in Hartree."""
    probe = Fraction(1, 8)
    rows = ((Fraction(1, 8), Fraction(5, 16)), (Fraction(5, 16), -Fraction(1, 4)))
    return tuple(Fraction(4, 3) * (a**2 / (probe + 2) + b**2 / (probe - 2)) for a, b in rows)


if __name__ == "__main__":
    for orbital, value in enumerate(exact_sigma_c()):
        print(orbital, value, float(value), "Ha")
