"""Real resolution-of-identity Coulomb integrals on the CPU."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular


def reconstruct(three_center, metric):
    """Return C J⁻¹ Cᵀ in Ha as a float64 matrix in the supplied pair order.

    C has one row per orbital pair and one column per auxiliary function.
    J must be positive definite and exactly symmetric in its input dtype.
    Invalid shapes, types or nonfinite values raise ValueError. A failed
    Cholesky factorization raises numpy.linalg.LinAlgError.
    """
    c = np.asarray(three_center)
    j = np.asarray(metric)
    if c.ndim != 2 or not c.size or j.shape != (c.shape[1], c.shape[1]):
        raise ValueError("expected nonempty C[p, m] and J[m, m]")
    if c.dtype.kind not in "iuf" or j.dtype.kind not in "iuf":
        raise ValueError("C and J must be real numeric arrays")
    if not np.array_equal(j, j.T):
        raise ValueError("J must be symmetric")

    c = np.asarray_chkfinite(c, dtype=np.float64, order="C")
    j = np.asarray_chkfinite(j, dtype=np.float64)
    lower = cholesky(j, lower=True, check_finite=False)
    factors = solve_triangular(lower, c.T, lower=True, check_finite=False)
    return factors.T @ factors
