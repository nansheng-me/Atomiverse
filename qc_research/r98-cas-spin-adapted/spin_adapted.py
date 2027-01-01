"""Real CAS(2,2) spin projection in the complete two-electron determinant basis."""

import numpy as np
from scipy.linalg import block_diag


def project(ci):
    """Return unnormalized singlet and triplet parts of real CI vectors (..., 6).

    Order the determinants as αα, 00, 01, 10, 11, ββ with α created before β.
    """
    ci = np.asarray(ci)
    if ci.shape[-1:] != (6,) or not np.isrealobj(ci):
        raise ValueError("expected real CAS(2,2) coefficients with shape (..., 6)")
    ci = np.asarray(ci, dtype=np.float64)
    singlet = np.zeros_like(ci)
    triplet = ci.copy()
    singlet[..., 1] = ci[..., 1]
    singlet[..., 4] = ci[..., 4]
    triplet[..., 1] = triplet[..., 4] = 0.0

    # Only 01 and 10 mix. Halve before combining only when overflow is
    # possible, so equal subnormal coefficients survive the projection.
    a, b = ci[..., 2], ci[..., 3]
    large = np.maximum(np.abs(a), np.abs(b)) > np.finfo(np.float64).max / 2
    pre_scale = np.where(large, 0.5, 1.0)
    a, b = a * pre_scale, b * pre_scale
    post_scale = 0.5 / pre_scale
    singlet[..., 2] = singlet[..., 3] = (a + b) * post_scale
    triplet[..., 2] = (a - b) * post_scale
    triplet[..., 3] = -triplet[..., 2]
    return singlet, triplet


def hubbard(t, u):
    """Return the six-determinant Hamiltonian for real hopping -t and on-site energy u."""
    if not np.isrealobj(t):
        raise TypeError("expected real hopping")
    hopping = -np.float64(t)
    h = np.array([[0.0, hopping], [hopping, 0.0]])
    middle = np.kron(h, np.eye(2)) + np.kron(np.eye(2), h)
    middle[0, 0] += u
    middle[3, 3] += u
    parallel = h.trace()
    return block_diag(parallel, middle, parallel)
