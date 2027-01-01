#!/usr/bin/env python3
"""Exact three-orbital self-energy measures, rounded only for JSON output."""

import json
from fractions import Fraction


def pin(h):
    """Return distinct poles, residues and raw moments in occupied/virtual order."""
    occupied = {}
    virtual = {}
    for shift, numerator in ((-h, 1), (h, 9)):
        omega = Fraction(3, 2) + shift
        coupling = (omega**2 - 1) / 4
        energy = Fraction(1, 2) + omega
        # Combine equal poles before rounding, including both modes at h = 0.
        occupied[-energy] = occupied.get(-energy, 0) + numerator / (64 * omega)
        virtual[energy] = virtual.get(energy, 0) + 2 * coupling**2 / omega

    clusters = []
    for measure in (occupied, virtual):
        poles = sorted(measure)
        moments = [sum(measure[p] * p**k for p in poles) for k in range(3)]
        clusters.append(
            {
                "poles": list(map(float, poles)),
                "residues": [float(measure[p]) for p in poles],
                "moments": list(map(float, moments)),
            }
        )
    return {"h": float(h), "clusters": clusters}


if __name__ == "__main__":
    cases = [pin(Fraction(1, 2**n)) for n in (18, 40)] + [pin(Fraction(0))]
    print(json.dumps(cases, allow_nan=False, indent=2))
