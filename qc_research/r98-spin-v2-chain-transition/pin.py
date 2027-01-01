#!/usr/bin/env python3
"""Full Hilbert-space reference for the open six-spin longitudinal response."""

import json
import platform

import numpy as np


def reference():
    """Return JSON-ready transition weights and moments from all 64 states."""
    n = 6
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    bond = (np.kron(x, x) + np.kron(y, y) + np.kron(z, z)).real / 4
    h = np.zeros((2**n, 2**n))
    for j in range(n - 1):
        h += np.kron(np.eye(2**j), np.kron(bond, np.eye(2 ** (n - j - 2))))

    energies, vectors = np.linalg.eigh(h)
    gaps = energies - energies[0]
    window = 1e-10
    if gaps[1] <= window:
        raise ValueError("Expected a unique ground state")
    local = np.empty((2**n, n))
    for j in range(n):
        sz = np.kron(np.eye(2**j), np.kron(z / 2, np.eye(2 ** (n - j - 1))))
        local[:, j] = sz @ vectors[:, 0]
    if np.linalg.norm(local.sum(axis=1)) > 1e-12:
        raise ValueError("Ground state must have total Sz zero")

    k = np.arange(n)
    phases = np.exp(-2j * np.pi * np.outer(k, k) / n) / np.sqrt(n)
    probes = local @ phases
    weights = np.abs(vectors.T @ probes) ** 2
    m0 = weights.sum(axis=0)
    m1 = gaps @ weights

    # Sum over each multiplet before comparing eigenbases.
    starts = [0]
    for i, gap in enumerate(gaps):
        if gap - gaps[starts[-1]] > window:
            starts.append(i)
    return {
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
        "model": "Open Heisenberg chain, N=6, J=1, S=Pauli/2, hbar=a=1, T=0",
        "probe": "Szz, sum_j exp(-2 pi i k j / 6) Sz_j / sqrt(6)",
        "units": "Unit-area deltas, gaps and m1 in J, weights and m0 dimensionless",
        "q_indices": k.tolist(),
        "ground_energy": energies[0].item(),
        "gaps": gaps[starts].tolist(),
        "weights": np.add.reduceat(weights, starts, axis=0).tolist(),
        "m0": m0.tolist(),
        "m1": m1.tolist(),
        "direct_m0": np.sum(np.abs(probes) ** 2, axis=0).tolist(),
        "direct_m1": np.sum(probes.conj() * (h @ probes - energies[0] * probes), axis=0).real.tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(reference(), allow_nan=False))
