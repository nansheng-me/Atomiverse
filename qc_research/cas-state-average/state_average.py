"""Spin-summed active-space densities for one alpha and one beta electron."""

import numpy as np


def state_average(roots, weights):
    """Return float64 1- and 2-RDMs in pq and pqst order on the CPU.

    roots[r, i, j] is the real amplitude of |i alpha, j beta> in a shared
    orthonormal spatial basis. Each squared norm and the sum of nonnegative
    probabilities must be one within 1e-12 absolute. Validation preserves
    wider input precision and promotes narrower inputs to float64. Invalid
    inputs raise ValueError, including invalid roots with zero probability.
    """
    roots = np.asarray(roots)
    weights = np.asarray(weights)
    if roots.ndim != 3 or not roots.size or roots.shape[1] != roots.shape[2]:
        raise ValueError("expected nonempty CI roots of shape (roots, n, n)")
    if weights.shape != (len(roots),):
        raise ValueError("provide one probability per CI root")
    if roots.dtype.kind not in "iuf" or weights.dtype.kind not in "iuf":
        raise ValueError("CI roots and probabilities must be real numbers")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("probabilities must be finite and nonnegative")
    total = weights.sum(dtype=np.promote_types(weights.dtype, np.float64))
    if abs(total - 1) > 1e-12:
        raise ValueError("probabilities must sum to one")
    norms2 = np.einsum("rij,rij->r", roots, roots, dtype=np.promote_types(roots.dtype, np.float64))
    if not np.isfinite(norms2).all() or np.any(abs(norms2 - 1) > 1e-12):
        raise ValueError("each CI root must be finite and normalized")

    roots = np.asarray(roots, dtype=np.float64, order="C")
    weights = np.asarray(weights, dtype=np.float64)
    n = roots.shape[1]
    one = np.zeros((n, n))
    # Keep each CI matrix contiguous in the outer product (physical order psqt).
    pair = np.zeros((n, n, n, n)).transpose(0, 2, 1, 3)
    work = np.empty_like(pair)
    for c, weight in zip(roots, weights, strict=True):
        if weight == 0:
            continue
        one += weight * (c @ c.T + c.T @ c)
        np.einsum("ps,qt->pqst", weight * c, c, out=work)
        pair += work
    # Particle exchange is linear, so add beta-alpha once after averaging.
    np.add(pair, pair.transpose(2, 3, 0, 1), out=work)
    return one, work
