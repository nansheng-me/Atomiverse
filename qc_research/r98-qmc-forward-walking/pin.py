#!/usr/bin/env python3
"""Print independent harmonic-oscillator moment pins as JSON Lines."""

import json

from pyscf.gto import gaussian_int


def reference(alpha, omega):
    """Normalize even half-line integrals for the mixed and pure densities."""
    q = (alpha + omega) / 2
    mixed = gaussian_int(2, q) / gaussian_int(0, q)
    pure = gaussian_int(2, omega) / gaussian_int(0, omega)
    return mixed, pure, mixed - pure


if __name__ == "__main__":
    for alpha, omega in ((0.5, 1), (1, 1), (2, 1), (0.75, 1.5)):
        mixed, pure, bias = reference(alpha, omega)
        record = {"alpha": alpha, "omega": omega, "mixed": mixed, "pure": pure, "bias": bias}
        print(json.dumps(record))
