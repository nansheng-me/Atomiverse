"""Independent analytic and partial-trace checks for bipartite pure states."""

import json
import math

import numpy as np

ATOL = 1e-12

# Equal rows give a rank-one reduced state. Flipping the last phase makes
# the rows orthogonal with equal squared norms, giving eigenvalues 1/2, 1/2.
PRODUCT = np.array([[1, 1j], [1, 1j]]) / 2
ENTANGLED = np.array([[1, 1j], [1, -1j]]) / 2

# Orthogonal rows or columns give their squared norms as Schmidt weights.
CASES = {
    "product": (PRODUCT, 0.0),
    "maximal": (ENTANGLED, math.log(2)),
    "basis": (np.array([[0.0, 1.0], [0.0, 0.0]]), 0.0),
    "isometry": (np.eye(4, 3) / math.sqrt(3), math.log(3)),
    "unequal": (
        np.array([[math.sqrt(0.75), 0.0, 0.0], [0.0, 0.5, 0.0]]),
        -0.75 * math.log(0.75) - 0.25 * math.log(0.25),
    ),
}


def dense_entropy(c):
    """Trace B out of the full pure-state projector, then diagonalize rho_A."""
    m, n = c.shape
    projector = np.outer(c, c.conj()).reshape(m, n, m, n)
    rho = np.trace(projector, axis1=1, axis2=3)
    _check_density(rho)
    return _spectral_entropy(np.linalg.eigvalsh(rho))


def reduced_density(c):
    """Trace out B using extended precision for the row inner products."""
    dtype = np.result_type(c, np.longdouble)
    return np.einsum("ab,cb->ac", c, c.conj(), dtype=dtype).astype(c.dtype)


def reduced_entropy(rho):
    """Evaluate the entropy of a directly contracted reduced density in nats."""
    _check_density(rho)
    weights, vectors = np.linalg.eigh(rho)
    _check_spectrum(weights)
    # Re-evaluate each Rayleigh quotient against the original matrix. Near a
    # null space, eigenvalue roundoff can otherwise dominate -p log(p).
    numerator = np.vecdot(vectors, rho @ vectors, axis=0).real
    denominator = np.vecdot(vectors, vectors, axis=0).real
    return _spectral_entropy(numerator / denominator)


def _check_density(rho):
    if not np.isfinite(rho).all():
        raise ValueError("Nonfinite reduced density matrix")
    np.testing.assert_allclose(rho, rho.conj().T, atol=ATOL, rtol=0, equal_nan=False)
    np.testing.assert_allclose(np.trace(rho), 1, atol=ATOL, rtol=0, equal_nan=False)


def _check_spectrum(weights):
    if not np.isfinite(weights).all() or weights.min() < -ATOL:
        raise ValueError("Invalid reduced density spectrum")


def _spectral_entropy(weights):
    _check_spectrum(weights)
    # After the positivity check only roundoff negatives and zeros contribute zero.
    return math.fsum(-p * math.log(p) for p in weights if p > 0)


if __name__ == "__main__":
    for name, (state, analytic) in CASES.items():
        dense = dense_entropy(state)
        np.testing.assert_allclose(dense, analytic, atol=ATOL, rtol=0, equal_nan=False)
        print(
            json.dumps(
                {
                    "input": name,
                    "dimensions": state.shape,
                    "units": "nats",
                    "analytic": analytic,
                    "dense": dense,
                    "atol": ATOL,
                    "rtol": 0,
                },
                allow_nan=False,
            )
        )
