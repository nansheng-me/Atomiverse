"""Exact three-point slopes of the FLL pair energy for a five-orbital shell."""

import json
from fractions import Fraction
from itertools import product
from math import comb

ORBITALS = 5
ATOL_EV = 1e-12


def pair_slopes(a: int, b: int, u: Fraction, j: Fraction) -> tuple[Fraction, Fraction]:
    """Count unordered pairs at integer fillings with one spin held fixed."""
    parallel = u - j

    def energy(t, fixed):
        return u * (t * fixed) + parallel * (comb(t, 2) + comb(fixed, 2))

    def slope(t, fixed):
        if 0 < t < ORBITALS:
            return (energy(t + 1, fixed) - energy(t - 1, fixed)) / 2
        step = 1 if t == 0 else -1
        return (-3 * energy(t, fixed) + 4 * energy(t + step, fixed) - energy(t + 2 * step, fixed)) / (2 * step)

    return slope(a, b), slope(b, a)


def cases():
    """Yield CPU inputs and independent rational shifts in spin order."""
    for u_text, j_text in (("0", "0"), ("4", "0"), ("4", "0.8"), ("5", "1.8")):
        u, j = Fraction(u_text), Fraction(j_text)
        for a, b in product(range(ORBITALS + 1), repeat=2):
            yield (a, b, float(u), float(j)), pair_slopes(a, b, u, j)


if __name__ == "__main__":
    for (n_up, n_down, u_ev, j_ev), shifts in cases():
        record = {
            "n_up": n_up,
            "n_down": n_down,
            "u_ev": u_ev,
            "j_ev": j_ev,
            "shifts_ev": [str(value) for value in shifts],
            "atol_ev": ATOL_EV,
        }
        print(json.dumps(record, allow_nan=False))
