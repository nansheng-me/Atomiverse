#!/usr/bin/env python3
"""Exact radial reference for the three-dimensional pair cusp in atomic units."""

import json
from fractions import Fraction


def radial_rows():
    """Use the harmonic degree to eliminate the angular dependence off the node."""
    for degree, spin in enumerate(("opposite", "same")):
        for slope in (Fraction(1, 2), Fraction(1, 4)):
            residue = 1 - 2 * (degree + 1) * slope
            for exponent in (4, 10, 16, 20):
                radius = Fraction(1, 2**exponent)
                ar = slope * radius
                scaled_energy = (residue + ar) / (1 + ar)
                yield {
                    "spin": spin,
                    "slope": str(slope),
                    "radius": str(radius),
                    "residue": str(residue),
                    "rK": str(scaled_energy - 1),
                    "rE": str(scaled_energy),
                    "E": str(scaled_energy / radius),
                }


if __name__ == "__main__":
    print(json.dumps({"rows": list(radial_rows())}, sort_keys=True))
