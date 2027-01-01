#!/usr/bin/env python3
"""Project two independent cluster resolvents onto the first two orbitals."""

import json

import numpy as np

BETA = 8.0
MU = 0.1
Z = MU + 1j * np.pi * (2 * np.arange(4) + 1) / BETA
H = np.array([[0.2, 0.12 + 0.08j], [0.12 - 0.08j, -0.3]])
V = np.array([[0.35], [0.16 - 0.11j]])
B = 0.55
U = np.array([[0.18 + 0.09j], [-0.28]])
A = -0.45

H0 = np.block([[H, V], [V.conj().T, B]])
aux = np.vstack((U, 0))
H1 = np.block([[H0, aux], [aux.conj().T, A]])


def project(cluster, z):
    """Return the impurity block in inverse eV after full-space inversion."""
    np.testing.assert_array_equal(cluster, cluster.conj().T)
    shifted = z[:, None, None] * np.eye(len(cluster)) - cluster
    return np.ascontiguousarray(np.linalg.inv(shifted)[:, : len(H), : len(H)])


def pole(z):
    """Analytic self-energy in eV from eliminating the auxiliary level."""
    return (U @ U.conj().T) / (z[:, None, None] - A)


if __name__ == "__main__":
    record = {
        "energy_unit": "eV",
        "propagator_unit": "1/eV",
        "beta_per_eV": BETA,
        "mu": MU,
        "b": B,
        "a": A,
    }
    for name, values in {
        "h": H,
        "v": V,
        "u": U,
        "z": Z,
        "sigma": pole(Z),
        "G0": project(H0, Z),
        "G": project(H1, Z),
    }.items():
        record[name] = np.stack((values.real, values.imag), axis=-1).tolist()
    print(json.dumps(record, allow_nan=False))
