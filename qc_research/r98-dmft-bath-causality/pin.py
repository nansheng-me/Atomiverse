#!/usr/bin/env python3
"""Analytic two-pole Pick spectra in the common orbital eigenbasis."""

import json
from fractions import Fraction
from math import pi, sqrt


def spectrum(a):
    """Solve the two frequency quadratics with exact trace and determinant."""
    roots = []
    for weight in (a, 1):
        trace = Fraction(3, 5) * (1 + weight)
        determinant = Fraction(1, 25) * weight
        gap = sqrt(trace**2 - 4 * determinant)
        roots.extend(((trace - gap) / 2, (trace + gap) / 2))
    return sorted(roots)


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "beta_per_eV": pi,
                "omega_eV": [1, 3],
                "poles_eV": [1, -1],
                "residues_eV2": ["I", "P_minus + a P_plus"],
                "cases": [{"a": float(a), "eigenvalues": spectrum(a)} for a in (Fraction(1, 4), 0, Fraction(-1, 4))],
            }
        )
    )
