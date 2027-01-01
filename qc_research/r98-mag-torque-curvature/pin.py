"""Analytic spin-rotation Hessians for the labeled four-site ring."""

import json

import numpy as np
from scipy.sparse.csgraph import laplacian

EDGES = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
J = np.array([1.0, 0.75, 1.25, 0.5])
MODELS = {
    "bilinear": np.zeros_like(J),
    "mixed": np.array([0.125, -0.0625, 0.0, 0.0625]),
}
STATES = {
    "aligned": np.array([1, 1, 1, 1]),
    "alternating": np.array([1, -1, 1, -1]),
}


def analytic_hessian(signs, edges, j, k):
    """Return the energy expansion in site-major x,y order (meV/rad²)."""
    left, right = edges.T
    j = np.asarray(j, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    weights = signs[left] * signs[right] * j + 2 * k
    adjacency = np.zeros((len(signs), len(signs)))
    adjacency[left, right] = adjacency[right, left] = weights
    scalar = laplacian(adjacency, normed=False, symmetrized=False)
    return np.kron(scalar, np.eye(2))


if __name__ == "__main__":
    matrices = {
        model: {state: analytic_hessian(signs, EDGES, J, k).tolist() for state, signs in STATES.items()}
        for model, k in MODELS.items()
    }
    print(json.dumps(matrices, allow_nan=False))
