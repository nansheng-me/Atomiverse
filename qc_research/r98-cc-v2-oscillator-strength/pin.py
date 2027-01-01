#!/usr/bin/env python3
"""Independent length-gauge Lehmann spectrum of the original Hermitian model."""

import json

import numpy as np


def model():
    """Return H in Hartree and the x, y, z dipoles in e a0."""
    h = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, 2]], dtype=np.complex128)
    dipoles = np.zeros((3, 3, 3), dtype=np.complex128)
    x, y, z = dipoles
    x[0, 0], x[1, 1] = 1 / 2, -1 / 2
    y[0, 2] = y[2, 0] = 1 / 2
    z[0, 1], z[1, 0] = 1j / 4, -1j / 4
    z[1, 2] = z[2, 1] = 1 / 4
    return h, dipoles


def lehmann(h, dipoles):
    """Project each dipole applied to the ground ket onto all excited kets."""
    energies, states = np.linalg.eigh(h)
    gaps = energies[1:] - energies[0]
    amplitudes = states[:, 1:].conj().T @ (dipoles @ states[:, 0]).T
    weights = np.abs(amplitudes) ** 2
    return gaps, weights, (2 / 3) * gaps * weights.sum(axis=1)


if __name__ == "__main__":
    h, dipoles = model()
    gaps, weights, strengths = lehmann(h, dipoles)
    operators = dict(zip(("H", "Dx", "Dy", "Dz"), (h, *dipoles), strict=True))
    print(
        json.dumps(
            {
                "numpy": np.__version__,
                "convention": "zero-based upper [i,j,real,imag], Hermitian completion, omitted zeros",
                "inputs": {
                    name: [
                        [int(i), int(j), matrix[i, j].real, matrix[i, j].imag]
                        for i, j in zip(*np.nonzero(np.triu(matrix)), strict=True)
                    ]
                    for name, matrix in operators.items()
                },
                "units": {
                    "H_and_gaps": "Ha",
                    "dipoles": "e a0",
                    "weights_and_sums": "(e a0)^2",
                    "strengths": "dimensionless",
                },
                "gaps": gaps.tolist(),
                "weights_xyz": weights.tolist(),
                "summed_weights": weights.sum(axis=1).tolist(),
                "strengths": strengths.tolist(),
            },
            allow_nan=False,
        )
    )
