"""Stable, real Bethe-Salpeter spectra on the CPU."""

import numpy as np
from scipy.linalg import cholesky, issymmetric, svdvals
from scipy.linalg.lapack import dpocon


def _stability_factor(block):
    """Return R with block = R.T @ R, rejecting numerically singular blocks."""
    try:
        factor = cholesky(block)
    except np.linalg.LinAlgError as exc:
        raise ValueError("A-B and A+B must be positive definite") from exc
    # Roundoff can give an exact zero mode a positive Cholesky pivot.
    rcond, info = dpocon(factor, np.linalg.norm(block, 1))
    if info != 0 or not np.isfinite(rcond) or rcond <= len(block) * np.finfo(float).eps:
        raise ValueError("A-B and A+B must be numerically positive definite")
    return factor


def roots(A, B):
    """Return all 2N signed BSE roots in ascending order (Ha), including repeats.

    A and B are real symmetric float64 resonant and coupling blocks in Ha,
    indexed by the same N transitions. Both A-B and A+B must be numerically
    positive definite. Invalid inputs and unstable modes raise ValueError.
    """
    A, B = np.asarray(A), np.asarray(B)
    if A.ndim != 2 or A.size == 0 or A.shape[0] != A.shape[1] or A.shape != B.shape:
        raise ValueError("expected matching nonempty square blocks")
    for block in (A, B):
        if block.dtype != np.float64 or not np.isfinite(block).all():
            raise ValueError("expected finite real float64 blocks")
        if not issymmetric(block, atol=1e-13, rtol=0):
            raise ValueError("blocks must be symmetric to 1e-13 Ha")

    minus = _stability_factor(A - B)
    plus = _stability_factor(A + B) if B.any() else minus
    # (A-B)(A+B) is similar to C @ C.T for C = minus @ plus.T.
    # Use C directly to avoid squaring small frequencies.
    omega = svdvals(minus @ plus.T)[::-1]
    if not np.isfinite(omega).all() or omega[0] <= 0:
        raise ValueError("expected finite positive frequencies")
    return np.concatenate((-omega[::-1], omega))
