"""Single spin 3/2 in descending Sz order, with hbar = kB = muB = 1."""

import numpy as np

CASES = ((0.0, 0.0), (0.6, 0.0), (0.6, 0.17), (1e-12, 0.0))
BETAS = (0.5, 2.0, 5.0)
G = np.array([[1.2, 0.3, -0.2], [0.3, 1.0, 0.1], [-0.2, 0.1, 1.4]])

PLUS = np.diag(np.sqrt([3, 4, 3]), 1)
SZ = np.diag([1.5, 0.5, -0.5, -1.5])
SPIN = np.array([(PLUS + PLUS.T) / 2, (PLUS - PLUS.T) / (2j), SZ])
MOMENTS = np.einsum("ij,jab->iab", G, SPIN)


def hamiltonian(d, b):
    """Return H0 for axial anisotropy d and a fixed z bias b."""
    return d * (SZ @ SZ - 0.25 * np.eye(4)) - b * MOMENTS[2]
