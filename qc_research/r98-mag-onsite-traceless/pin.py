#!/usr/bin/env python3
"""Independent dense reference in the Pauli product and triplet bases."""

import json

import numpy as np
from pyscf import lib


def dense_operators(tensors):
    """Contract before projecting so no spin-one generator is assumed."""
    s = lib.PauliMatrices / 2
    identity = np.eye(2)
    total = np.kron(s, identity) + np.kron(identity, s)
    c = 1 / np.sqrt(2)
    triplet = np.array([[1, 0, 0], [0, c, 0], [0, c, 0], [0, 0, 1]])
    pair = np.einsum("nij,iab,jbc->nac", tensors, total, total)
    half = np.einsum("nij,iab,jbc->nac", tensors, s, s)
    return {"one": triplet.T @ pair @ triplet, "half": half}


def components(matrices):
    """Preserve both quadratures in JSON."""
    return {"real": matrices.real.tolist(), "imag": matrices.imag.tolist()}


def main():
    probes = [np.diag([1, -1, 0]) / np.sqrt(2), np.diag([1, 1, -2]) / np.sqrt(6)]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        unit = np.zeros((3, 3))
        unit[i, j] = unit[j, i] = 1 / np.sqrt(2)
        probes.append(unit)
    mixed = np.array([[2, 1, -2], [1, -3, 3], [-2, 3, 1]])
    tensors = np.stack([*probes, mixed, mixed + np.eye(3)])
    result = {}
    for spin, raw in dense_operators(tensors).items():
        d = raw.shape[-1]
        mean = np.trace(raw, axis1=1, axis2=2) / d
        centered = raw - mean[:, None, None] * np.eye(d)
        flat = centered[:5].reshape(5, -1)
        design = np.hstack((flat.real, flat.imag)).T
        singular = np.linalg.svd(design, compute_uv=False)
        result[spin] = {
            "probes": components(centered[:5]),
            "mixed": components(centered[5]),
            "shift": components(raw[6] - raw[5]),
            "singular_values": singular.tolist(),
            "rank": int(np.count_nonzero(singular > 1e-12)),
        }
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
