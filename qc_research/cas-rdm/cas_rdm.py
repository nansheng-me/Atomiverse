"""Fixed-particle-number checks for real spin-summed active-space densities."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np


class Residuals(NamedTuple):
    """Absolute errors per spatial orbital pair and in the two total counts."""

    contraction: np.ndarray
    electrons: float
    pairs: float


def _has_masked_entries(value, ndim):
    # Array conversion can discard masks on rows or blocks nested in sequences.
    if ndim and isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_has_masked_entries(part, ndim - 1) for part in value)
    return np.ma.is_masked(value)


def rdm_residuals(gamma, Gamma, n: int) -> Residuals:
    """Check γ[p,q] and ordered Γ[p,q,r,s] against an independent active electron count.

    Densities are dimensionless in orthonormal spatial orbitals. Return the
    absolute errors in sum_r Γ[p,q,r,r], tr γ and sum_pr Γ[p,p,r,r].
    A masked entry in either density raises ValueError.
    """
    if _has_masked_entries(gamma, 2) or _has_masked_entries(Gamma, 4):
        raise ValueError("densities must have no masked entries")
    one, two = np.asarray(gamma), np.asarray(Gamma)
    if one.ndim != 2 or not one.size or one.shape[0] != one.shape[1]:
        raise ValueError("gamma must be a nonempty square matrix")
    m = one.shape[0]
    if two.shape != (m,) * 4:
        raise ValueError("Gamma must have shape (m, m, m, m) matching gamma")
    if not np.isscalar(n) or np.asarray(n).dtype.kind not in "iu" or not 1 <= n <= 2 * m:
        raise ValueError("n must be an integer in [1, 2m]")
    n = int(n)
    if one.dtype.kind not in "iuf" or two.dtype.kind not in "iuf":
        raise ValueError("densities must be real numeric arrays")
    one = np.asarray_chkfinite(one, dtype=np.float64)
    two = np.asarray_chkfinite(two, dtype=np.float64)

    contracted = np.einsum("pqrr->pq", two)
    pairs = np.einsum("pprr->", two)
    return Residuals(
        np.abs(contracted - (n - 1) * one),
        abs(float(np.trace(one)) - n),
        abs(float(pairs) - n * (n - 1)),
    )
