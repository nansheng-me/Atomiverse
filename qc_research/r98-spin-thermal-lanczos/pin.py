#!/usr/bin/env python3
"""Independent Pauli-matrix and spin-multiplet pin for the open chain."""

import json
import platform

import numpy as np

BETA = np.array([0.0, 0.0001, 0.25, 1.0, 2.0])


def hamiltonian():
    """Build all three bonds with site zero the leftmost tensor factor."""
    pauli = (
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.diag([1, -1]),
    )
    bond = sum(np.kron(s, s) for s in pauli) / 4
    matrix = sum(np.kron(np.kron(np.eye(2**i), bond), np.eye(2 ** (2 - i))) for i in range(3))
    np.testing.assert_array_equal(matrix, matrix.conj().T)
    np.testing.assert_array_equal(matrix.imag, 0)
    return matrix.real


def multiplets():
    """Return the quintet, three triplets and two singlets with multiplicity."""
    triplets = -0.25 + np.arange(-1, 2) / np.sqrt(2)
    singlets = -0.75 + np.array([-1, 1]) * np.sqrt(3) / 2
    return np.repeat([0.75, *triplets, *singlets], [5, 3, 3, 3, 1, 1])


def spectral_terms(levels):
    """Return E**k exp(-beta E) indexed by temperature, power and eigenstate."""
    powers = np.stack((np.ones_like(levels), levels, levels**2))
    return np.exp(-BETA[:, None, None] * levels) * powers


if __name__ == "__main__":
    energies, _ = np.linalg.eigh(hamiltonian())
    moments = spectral_terms(energies).sum(axis=-1)
    analytic = multiplets()
    np.testing.assert_allclose(energies, np.sort(analytic), atol=1e-12, rtol=0)
    np.testing.assert_allclose(moments, spectral_terms(analytic).sum(axis=-1), atol=1e-12, rtol=0)
    z, first, second = moments.T
    energy = first / z
    print(
        json.dumps(
            {
                "model": "open spin-1/2 Heisenberg chain",
                "sites": 4,
                "D": len(energies),
                "J": 1,
                "kB": 1,
                "field": 0,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "beta": BETA.tolist(),
                "moments": moments.tolist(),
                "Z": z.tolist(),
                "U": energy.tolist(),
                "C": (BETA**2 * (second / z - energy**2)).tolist(),
            },
            allow_nan=False,
        )
    )
