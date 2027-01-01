"""First-enlargement selected CI for a closed-shell seed on CPU."""

from itertools import combinations
from math import comb

import numpy as np


def _real_array(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real numeric data")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def select_weights(h, g, coefficients, occ, cutoffs):
    """Project a normalized real FCI table onto each first selected space.

    Supply symmetric one-body h and chemists' g (Ha), occ electrons per spin,
    and a vector of nonnegative thresholds (Ha). Both coefficient axes use
    ascending occupation masks. Each result gives cutoff, alpha and beta masks,
    count, the unnormalized weight matrix, recovered norm squared and missing
    weight. Results follow input order, including repeated thresholds.
    """
    h = _real_array(h, "h")
    g = _real_array(g, "g")
    coefficients = _real_array(coefficients, "coefficients")
    cutoffs = _real_array(cutoffs, "cutoffs")
    if h.ndim != 2 or h.shape[0] != h.shape[1] or g.shape != (len(h),) * 4:
        raise ValueError("Expected h[n,n] and g[n,n,n,n]")
    n = len(h)
    if isinstance(occ, bool) or not isinstance(occ, (int, np.integer)) or not 1 <= occ <= n:
        raise ValueError("occ must be a positive integer at most the number of orbitals")
    occ = int(occ)
    if cutoffs.ndim != 1 or not cutoffs.size or np.any(cutoffs < 0):
        raise ValueError("Supply a nonempty vector of nonnegative cutoffs")
    if coefficients.shape != (comb(n, occ),) * 2:
        raise ValueError("Expected a full square coefficient table for the spin sector")
    weights = np.square(coefficients)
    if abs(weights.sum() - 1) > 1e-12:
        raise ValueError("FCI coefficients must have unit squared norm within 1e-12")

    # Only T[a,i,:,:] can enter. Since a != i, only its diagonal needs f[a,i].
    blocks = g[occ:, :occ].copy()
    f = (h[occ:, :occ] - 0.5 * np.einsum("ajji->ai", g[occ:, :, :, :occ])) * (1 / (2 * occ))
    diagonal = np.arange(n)
    blocks[:, :, diagonal, diagonal] += f[:, :, None]
    scores = np.abs(blocks).max(axis=(2, 3)) * 0.5

    seed = (1 << occ) - 1
    admission = {seed: np.inf}
    for a in range(occ, n):
        for i in range(occ):
            single = seed ^ (1 << i) ^ (1 << a)
            bound = scores[a - occ, i]
            admission[single] = bound
            # Each ordered (j < i, b > a) gives a unique double from this seed.
            for b in range(a + 1, n):
                for j in range(i):
                    double = single ^ (1 << j) ^ (1 << b)
                    admission[double] = min(bound, 0.5 * abs(g[a, i, b, j]))

    masks = sorted(sum(1 << i for i in occupied) for occupied in combinations(range(n), occ))
    spin = np.array([admission.get(mask, 0.0) for mask in masks])
    results = []
    for cutoff in cutoffs:
        indices = np.flatnonzero(spin > cutoff)
        selected = [masks[k] for k in indices]
        projected = weights[np.ix_(indices, indices)]
        recovered = float(projected.sum(dtype=np.longdouble))
        results.append(
            {
                "cutoff": float(cutoff),
                "alpha": selected,
                "beta": selected.copy(),
                "count": projected.size,
                "weights": projected,
                "recovered": recovered,
                "missing": 1 - recovered,
            }
        )
    return results
