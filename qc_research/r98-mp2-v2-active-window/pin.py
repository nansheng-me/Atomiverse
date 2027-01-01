#!/usr/bin/env python3
"""Exact double-excitation sums for the seven-orbital canonical model."""

from fractions import Fraction
from itertools import combinations, product

from model import ENERGY_100, A, B


def integral(i, a, j, b):
    """Return (ia|jb) in thousandths of a Hartree from the original labels."""
    return A[i][a - 3] * A[j][b - 3] + B[i][a - 3] * B[j][b - 3]


def spin_doubles(occupied, virtual):
    """Enumerate each excited determinant once and return exact OS and SS energies in Ha."""
    opposite = same = Fraction()
    for (i, s), (j, t) in combinations(product(occupied, (0, 1)), 2):
        for (a, u), (b, v) in combinations(product(virtual, (0, 1)), 2):
            coupling = integral(i, a, j, b) if (s, t) == (u, v) else 0
            if (s, t) == (v, u):
                coupling -= integral(i, b, j, a)
            if coupling:
                delta = ENERGY_100[i] + ENERGY_100[j] - ENERGY_100[a] - ENERGY_100[b]
                # (1/1000 Ha)^2 divided by 1/100 Ha gives 1/10000 Ha.
                term = Fraction(coupling**2, 10_000 * delta)
                if s == t:
                    same += term
                else:
                    opposite += term
    return opposite, same


if __name__ == "__main__":
    for name, holes, particles in (
        ("full", (0, 1, 2), (3, 4, 5, 6)),
        ("frozen", (1, 2), (3, 4, 5, 6)),
        ("window", (0, 1, 2), (4, 5)),
        ("both", (1, 2), (4, 5)),
        ("stale positions", (2, 0), (6, 4)),
    ):
        os_energy, ss_energy = spin_doubles(holes, particles)
        total = os_energy + ss_energy
        print(f"{name}: {float(total)} Ha = {total} Ha")
        if name == "both":
            print(f"opposite spin: {float(os_energy)} Ha, same spin: {float(ss_energy)} Ha")
