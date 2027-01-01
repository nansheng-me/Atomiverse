#!/usr/bin/env python3
"""Independent ordered-pair Dyson and explicit-spin reference for the Si probe."""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve

SILICON = Path(__file__).resolve().parents[1] / "fixtures" / "si.npz"
GROUP_GAP = 1e-8  # Ha


def silicon():
    """Load the KS data and define a spatial dipole in occupied-major order."""
    with np.load(SILICON, allow_pickle=False) as data:
        eps, eri, nocc = data["eps"], data["eri"], int(data["nocc"])
    k = np.arange(1, nocc * (eps.size - nocc) + 1)[:, None]
    dipole = ((k ** np.arange(1, 4)) % 37 - 18) / 64
    return eps, eri, nocc, dipole


def reference(eps, eri, nocc, dipole):
    """Return each spin Hamiltonian and its spectrum with projector strengths."""
    n = eps.size
    pairs = [(i, a) for i in range(nocc) for a in range(nocc, n)]
    gaps = eps[None, nocc:] - eps[:nocc, None]
    polar = np.zeros((n, n))
    polar[:nocc, nocc:] = -2 / gaps
    polar[nocc:, :nocc] = polar[:nocc, nocc:].T

    # Right multiplication by diagonal Pi scales the ordered-pair columns.
    bare = eri.reshape(n * n, n * n)
    screened = solve(np.eye(n * n) - bare * polar.ravel(), bare).reshape(eri.shape)
    direct = np.array([[screened[i, j, a, b] for j, b in pairs] for i, a in pairs])
    exchange = np.array([[eri[i, a, j, b] for j, b in pairs] for i, a in pairs])
    same = np.diag(gaps.ravel()) - direct + exchange
    spin = np.block([[same, exchange], [exchange, same]])

    spin_dipole = np.vstack((dipole, dipole))
    identity = np.eye(len(pairs))
    sectors = {}
    for name, sign in (("singlet", 1), ("triplet", -1)):
        basis = np.vstack((identity, sign * identity)) / np.sqrt(2)
        h = basis.T @ spin @ basis
        energies, vectors = eigh(h, driver="evd")
        groups = np.split(vectors.T, np.flatnonzero(np.diff(energies) > GROUP_GAP) + 1)
        probe = basis.T @ spin_dipole
        strengths = []
        for group in groups:
            projected = (group.T @ group) @ probe
            strengths.append(2 / 3 * np.sum(projected * (h @ projected)))
        sectors[name] = (h, energies, list(map(len, groups)), np.array(strengths))
    return sectors


if __name__ == "__main__":
    output = {
        name: {
            "energies_Ha": energies.tolist(),
            "multiplicities": sizes,
            "strengths": strengths.tolist(),
        }
        for name, (_, energies, sizes, strengths) in reference(*silicon()).items()
    }
    output["units"] = {"energies": "Ha", "dipole": "e bohr", "strengths": "dimensionless"}
    print(json.dumps(output, allow_nan=False))
