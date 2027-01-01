#!/usr/bin/env python3
"""Exact stretch derivatives for a spherical density centered on site 1."""

import json
from fractions import Fraction


def main():
    axis = [Fraction(n, 3) for n in (2, -1, 2)]
    # Speeds along the bond for fixed center of mass and unit bond extension.
    m1, m2 = 1, 2
    v1 = Fraction(-m2, m1 + m2)
    v2 = Fraction(m1, m1 + m2)
    origins = {"zero": 0, "constant": 0, "midpoint": (v1 + v2) / 2}
    cases = {}
    for charge in (0, 1):
        electrons = 2 - charge
        # The odd part of the electronic first moment about site 1 vanishes.
        q1, q2 = 1 - electrons, 1
        slopes = {name: q1 * (v1 - speed) + q2 * (v2 - speed) for name, speed in origins.items()}
        cases[charge] = {
            "electrons": electrons,
            "gradients_e": {name: [slope * x for x in axis] for name, slope in slopes.items()},
            "midpoint_minus_zero_e": [(slopes["midpoint"] - slopes["zero"]) * x for x in axis],
        }

    result = {
        "axis": axis,
        "mass_ratio": [m1, m2],
        "nuclear_charges_e": [1, 1],
        "bond_length_bohr": 2,
        "constant_origin_bohr": [1, -2, Fraction(1, 2)],
        "origin_speeds_along_axis": origins,
        "by_charge_e": cases,
    }
    print(json.dumps(result, default=str, sort_keys=True))


if __name__ == "__main__":
    main()
