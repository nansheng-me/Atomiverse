"""Independent acoustic sum rule reference in orthonormal relative coordinates."""

import json
import platform

import numpy as np
import scipy
from scipy.linalg import helmert

ATOL = 1e-12


def spring_case():
    """Return the perturbed three-atom chain and its exact projected matrix."""
    laplacian = np.array([[1, -1, 0], [-1, 3, -2], [0, -2, 2]])
    stiffness = np.array([[3, 1, 0], [1, 4, 1], [0, 1, 5]])
    exact = np.kron(laplacian, stiffness)
    t = np.tile([1, -1, 0], 3)
    u = np.zeros(9)
    u[2], u[5] = 1, -1
    defect = np.outer(t, t) + np.outer(t, u) + np.outer(u, t)
    return exact + defect / 8, exact


def dense_reference(phi):
    """Restrict to Helmert contrasts and lift back to Cartesian coordinates."""
    basis = np.kron(helmert(phi.shape[0] // 3), np.eye(3))
    relative = basis @ phi @ basis.T
    return basis.T @ relative @ basis


if __name__ == "__main__":
    phi, exact = spring_case()
    reference = dense_reference(phi)
    np.testing.assert_allclose(reference, exact, atol=ATOL, rtol=0)
    record = {
        "input": phi.tolist(),
        "reference": reference.tolist(),
        "units": "model force constants",
        "atol": ATOL,
        "rtol": 0,
        "analytic_max_error": float(np.max(np.abs(reference - exact))),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    print(json.dumps(record, allow_nan=False))
