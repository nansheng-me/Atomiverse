"""Independent Gauss-Chebyshev reference for the semicircular resolvent."""

import json

import numpy as np
from scipy.special import roots_chebyu

HALF_BANDWIDTHS = (2.0, 1.3)
UPPER = np.array(
    [0.05j, 1j, -0.6 + 0.05j, 0.6 + 0.05j, -1 + 0.05j, 1 + 0.05j, -1.5 + 0.05j, 1.5 + 0.05j, 1e4j, 1e8j, 1e12j]
)
GRID = np.r_[UPPER, UPPER.conj()]


def rule(order):
    """Return unit-band nodes and masses for the normalized semicircle."""
    x, weights = roots_chebyu(order)
    return x, 2 * weights / np.pi


def quadrature(z, half_bandwidth, nodes, masses):
    """Sum the scalar resolvent in inverse eV over the last axis."""
    return (1 / (np.asarray(z)[..., None] - half_bandwidth * nodes)) @ masses


if __name__ == "__main__":
    fine = rule(1024)
    for d in HALF_BANDWIDTHS:
        energies = d * GRID
        values = quadrature(energies, d, *fine)
        for a, b in zip(energies, values, strict=True):
            print(json.dumps([d, a.real, a.imag, b.real, b.imag], allow_nan=False))
