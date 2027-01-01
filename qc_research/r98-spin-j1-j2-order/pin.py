#!/usr/bin/env python3
"""Independent full-Hilbert-space pins for the periodic J1-J2 ring."""

import json
from functools import reduce

import numpy as np

SZ = np.diag([0.5, -0.5])
PLUS = np.array([[0.0, 1.0], [0.0, 0.0]])
MINUS = PLUS.T


def bond(n, i, distance):
    """Construct S_i dot S_(i+distance) in the site-ordered product basis."""
    factors = [np.eye(2)] * n
    j = (i + distance) % n
    factors[i], factors[j] = SZ, SZ
    result = reduce(np.kron, factors)
    factors[i], factors[j] = PLUS, MINUS
    flip = reduce(np.kron, factors)
    return result + (flip + flip.T) / 2


def ground_space(n):
    """Return the full spectrum, ground basis and staggered operator."""
    h = np.zeros((2**n, 2**n))
    d = np.zeros_like(h)
    for i in range(n):
        nearest = bond(n, i, 1)
        h += nearest + bond(n, i, 2) / 2
        d += (-1) ** i * nearest / n

    energies, vectors = np.linalg.eigh(h)
    q = vectors[:, energies - energies[0] <= 1e-10]
    np.testing.assert_equal(q.shape[1], 2)
    np.testing.assert_allclose(energies[0], -3 * n / 8, rtol=0, atol=1e-12)
    np.testing.assert_array_less(1e-6, energies[2] - energies[0])
    np.testing.assert_allclose(q.T @ q, np.eye(2), rtol=0, atol=1e-12)
    np.testing.assert_array_less(np.linalg.norm(h @ q - energies[0] * q), 1e-11)
    return energies, q, d


def measure(n, q, d):
    """Trace over a real or complex orthonormal basis given by the columns of q."""
    rank = q.shape[1]
    images = np.stack([bond(n, i, 1) @ q for i in range(n)])
    means = np.einsum("ij,rij->r", q.conj(), images).real / rank
    # Taking the real part symmetrizes the two bond operators.
    moments = np.einsum("ij,rij->r", images[0].conj(), images).real / rank
    dq = d @ q
    compressed = q.conj().T @ dq
    mean = np.trace(compressed).real / rank
    return {
        "bond_mean": means[0],
        "correlation": (moments - means[0] * means).tolist(),
        "dimer_mean": mean,
        "variance": np.vdot(dq, dq).real / rank - mean**2,
        "projected_variance": np.vdot(compressed, compressed).real / rank - mean**2,
    }


if __name__ == "__main__":
    for size in (6, 8):
        levels, basis, staggered = ground_space(size)
        record = {"n": size, "energy": levels[0], "rank": basis.shape[1], "gap": levels[2] - levels[0]}
        record.update(measure(size, basis, staggered))
        print(json.dumps(record, allow_nan=False))
