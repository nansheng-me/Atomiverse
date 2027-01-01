"""Rank-truncated Coulomb fitting on the CPU."""

import numpy as np


def fitted_pairs(metric, pairs, cutoff):
    """Return a float64 (rank, pair count) factor for eigenvalues strictly above cutoff.

    Supply a real symmetric positive semidefinite (m, m) metric and real
    (m, p) three-center integrals. The absolute cutoff has metric units.
    Large metrics are rescaled before diagonalization to avoid eigenvalue overflow.
    A fully discarded spectrum gives an empty (0, p) factor.
    """
    metric, pairs, cutoff = map(np.asarray, (metric, pairs, cutoff))
    if any(x.dtype.kind not in "iuf" for x in (metric, pairs, cutoff)):
        raise ValueError("metric, pairs and cutoff must be real numbers")
    if cutoff.ndim or not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("cutoff must be a finite nonnegative scalar")
    if metric.ndim != 2 or not np.array_equal(metric, metric.T):
        raise ValueError("metric must be a symmetric square matrix")
    if pairs.ndim != 2 or pairs.shape[0] != metric.shape[0]:
        raise ValueError("pairs must have one row per auxiliary function")

    metric = np.asarray_chkfinite(metric, dtype=np.float64)
    pairs = np.asarray_chkfinite(pairs, dtype=np.float64)

    # The spectral radius is at most m * max(abs(metric)). A power of two
    # above m leaves room for every eigenvalue in float64.
    scale = np.float64(1 << len(metric).bit_length())
    if np.max(np.abs(metric), initial=0) >= np.finfo(float).max / scale:
        metric = metric / scale
        cutoff = cutoff / scale
    else:
        scale = 1.0
    values, vectors = np.linalg.eigh(metric)
    # Allow roundoff at the scale of the symmetric eigenproblem, independent of the fitting cutoff.
    if values.size and values[0] < -values.size * np.finfo(float).eps * abs(values[-1]):
        raise ValueError("metric must be positive semidefinite")

    first = np.searchsorted(values, cutoff, side="right")
    weights = vectors[:, first:].T / (np.sqrt(values[first:, None]) * np.sqrt(scale))
    return weights @ pairs
