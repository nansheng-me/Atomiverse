#!/usr/bin/env python3
"""Scalar finite-pole reference in eV, independent of the bath factorization."""

import json
from math import hypot

ENERGIES = (-1.0, 2.0)
A = ((1, -1j), (1j, 1))
B = ((2, 1), (1, 1))
BAD = ((1, -2j), (2j, 1))
PROBES = (1j, 0.5 + 0.75j, -1 + 0.25j, 0.5 - 0.75j)


def pole_sum(energies, blocks, *, z=None, k=None):
    """Evaluate either Δ(z) or the coefficient of z^(-k-1), entry by entry."""
    if (z is None) == (k is None):
        raise ValueError("specify one frequency or one moment order")
    poles = tuple(zip(energies, blocks, strict=True))
    indices = range(len(blocks[0]))
    return [
        [
            sum(complex(block[a][b]) / (z - e) if z is not None else complex(block[a][b]) * e**k for e, block in poles)
            for b in indices
        ]
        for a in indices
    ]


def largest_imaginary_eigenvalue(matrix):
    """Upper eigenvalue of the 2×2 Hermitian imaginary part."""
    (a, b), (c, d) = matrix
    return (a.imag + d.imag + hypot(a.imag - d.imag, abs(b - c.conjugate()))) / 2


def pairs(matrix):
    return [[x.real, x.imag] for row in matrix for x in row]


if __name__ == "__main__":
    values = [pole_sum(ENERGIES, (A, B), z=z) for z in PROBES]
    invalid = pole_sum(ENERGIES, (BAD, B), z=PROBES[2])
    print(
        json.dumps(
            {
                "layout": "2x2 row-major [real, imaginary]",
                "energies_eV": ENERGIES,
                "residues_eV2": [pairs(A), pairs(B)],
                "probes_eV": [[z.real, z.imag] for z in PROBES],
                "delta_eV": [pairs(m) for m in values],
                "moments": {f"M{k}_eV{k + 2}": pairs(pole_sum(ENERGIES, (A, B), k=k)) for k in range(3)},
                "max_imag_eigenvalue_eV": {
                    "bad_residue_probe_2": largest_imaginary_eigenvalue(invalid),
                    "upper_probe_1": largest_imaginary_eigenvalue(values[1]),
                    "conjugated_probe_1": largest_imaginary_eigenvalue(values[3]),
                },
            },
            allow_nan=False,
        )
    )
