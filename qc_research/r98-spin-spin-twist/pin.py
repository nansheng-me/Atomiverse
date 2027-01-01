#!/usr/bin/env python3
"""Full Hilbert-space reference for transverse spectra of a twisted spin ring."""

import json
from functools import reduce

import numpy as np
from scipy.linalg import schur

TOL = 1e-10
DARK = 1e-14
CASES = (
    (4, 0.0),
    (4, np.pi / 2),
    (4, -np.pi / 2),
    (6, 0.0),
    (6, np.pi / 3),
    (6, -np.pi / 3),
    (6, 0.23),
    (6, 0.23 + np.pi / 3),
)


def spectrum(length, phi):
    """Return E0 and bright (gap, weight) lines keyed by (sigma, m).

    Raise ValueError if the ground-state splitting is at most TOL.
    """
    identity = np.eye(2)
    z = np.diag([0.5, -0.5])
    plus = np.array([[0.0, 1.0], [0.0, 0.0]])
    minus = plus.T

    def tensor(operators):
        return reduce(np.kron, (operators.get(j, identity) for j in range(length)))

    size = 2**length
    h = np.zeros((size, size), dtype=np.complex128)
    total_z = np.zeros((size, size))
    phi = float(phi)
    bonds = []
    for j in range(length):
        k = (j + 1) % length
        total_z += tensor({j: z})
        bond = tensor({j: z, k: z}).astype(complex)
        bond += 0.5 * np.exp(1j * phi) * tensor({j: plus, k: minus})
        bond += 0.5 * np.exp(-1j * phi) * tensor({j: minus, k: plus})
        h += bond
        if j < 2:
            bonds.append(bond)

    np.testing.assert_allclose(h, h.conj().T, atol=TOL, rtol=0, equal_nan=False)
    energies = np.linalg.eigvalsh(h)
    if not np.isfinite(energies).all() or energies[1] - energies[0] <= TOL:
        raise ValueError("Expected a finite spectrum with a unique ground state")

    sites = np.arange(length)
    fourier = np.exp(-2j * np.pi * np.outer(sites, sites) / length) / np.sqrt(length)
    # Each tensor configuration belongs to the orbit of its smallest rotation.
    grid = np.arange(size).reshape((2,) * length)
    rotations = np.stack([grid.transpose(np.roll(sites, j)).ravel() for j in sites])
    offset = rotations.argmin(axis=0)
    representatives, orbit, periods = np.unique(rotations.min(axis=0), return_inverse=True, return_counts=True)
    # Translation preserves total Sz, so one tensor configuration labels the whole orbit.
    magnetization = total_z.diagonal()[representatives]
    levels, states = [], []
    for m in sites:
        # A period-p orbit supports only phases with exp(i q_m p) = 1.
        basis = np.zeros((size, len(periods)), dtype=complex)
        basis[np.arange(size), orbit] = fourier[m, offset] * np.sqrt(length / periods[orbit])
        allowed = m * periods % length == 0
        for sz in np.unique(magnetization[allowed]):
            subspace = basis[:, allowed & (magnetization == sz)]
            # In a momentum block every translated bond commutator projects identically.
            product = (bonds[0] @ subspace).conj().T @ (bonds[1] @ subspace)
            current = 1j * length * (product - product.conj().T)
            joint, block = schur(subspace.conj().T @ h @ subspace + 1j * current)
            levels.append(joint.diagonal().real)
            states.append(subspace @ block)
    resolved = np.concatenate(levels)
    order = resolved.argsort()
    vectors = np.column_stack(states)[:, order]
    np.testing.assert_allclose(resolved[order], energies, atol=TOL, rtol=0, equal_nan=False)
    np.testing.assert_allclose(h @ vectors, vectors * energies, atol=TOL, rtol=0, equal_nan=False)
    ground = vectors[:, 0]
    np.testing.assert_allclose(np.linalg.norm(total_z @ ground), 0, atol=TOL, rtol=0)

    # Anchor each cluster at its first level, even for nearly equal spacings.
    starts = []
    start = 0
    while start < size:
        starts.append(start)
        start = np.searchsorted(energies, energies[start] + TOL, side="right")
    gaps = energies[starts] - energies[0]
    lines = {}
    for sigma, flip in ((1, plus), (-1, minus)):
        local = np.column_stack([tensor({j: flip}) @ ground for j in sites])
        excited = local @ fourier
        weights = np.abs(vectors.conj().T @ excited) ** 2
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("Invalid transition weight")
        norms = np.linalg.norm(excited, axis=0) ** 2
        np.testing.assert_allclose(weights.sum(axis=0), norms, atol=TOL, rtol=0)

        grouped = np.add.reduceat(weights, starts, axis=0)
        retained = []
        for m in range(length):
            lines[sigma, m] = [(gap, w) for gap, w in zip(gaps, grouped[:, m], strict=True) if w > DARK]
            retained.append(sum(w for _, w in lines[sigma, m]))
        np.testing.assert_allclose(retained, norms, atol=TOL, rtol=0)
        np.testing.assert_allclose(sum(retained), length / 2, atol=TOL, rtol=0)
    return energies[0], lines


if __name__ == "__main__":
    for length, phi in CASES:
        energy, bins = spectrum(length, phi)
        for (sigma, m), lines in bins.items():
            row = {"L": length, "phi": phi, "sigma": sigma, "m": m, "E0": energy, "lines": lines}
            print(json.dumps(row, allow_nan=False))
