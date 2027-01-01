"""CPU enumeration of discrete spin fields on a single Hubbard bond."""

from itertools import product
from operator import index

import numpy as np


@np.errstate(over="raise", invalid="raise")
def partition(t: float, u: float, beta: float, slices: int) -> tuple[float, int]:
    """Return the shifted finite-step grand partition sum and histories visited.

    Raise FloatingPointError if the sum or intermediate weights overflow.
    """
    t, u, beta = float(t), float(u), float(beta)
    slices = index(slices)
    if not np.isfinite([t, u, beta]).all() or u < 0 or beta <= 0:
        raise ValueError("Expected finite t, U >= 0 and beta > 0")
    if not 1 <= slices <= 31:
        raise ValueError("Expected 1 to 31 slices for signed 64-bit history IDs")

    delta = beta / slices
    c, s = np.cosh(delta * t / 2), np.sinh(delta * t / 2)
    half = np.array([[c, s], [s, c]])
    coupling = np.arccosh(np.exp(delta * u / 2))
    fields = np.array(list(product((-1, 1), repeat=2)))
    field_sums = fields.sum(axis=1)
    spins = np.array([1, -1])
    factors = np.exp(coupling * fields[:, None, :] * spins[:, None])
    # Scale columns of the left half step for each field pair and spin.
    table = (half * factors[:, :, None, :]) @ half

    total = 4**slices
    batch = 4096
    weight = 0.0
    visited = 0
    for start in range(0, total, batch):
        ids = np.arange(start, min(start + batch, total), dtype=np.int64)
        # The low two bits select the earliest slice, on the right.
        pair = ids & 3
        paths = table[pair]
        field_sum = field_sums[pair]
        for _ in range(1, slices):
            ids >>= 2
            pair = ids & 3
            paths = table[pair] @ paths
            field_sum += field_sums[pair]
        # det(I + P) = 1 + tr(P) + det(P). Only the fields change det(P).
        det_p = np.exp(coupling * field_sum[:, None] * spins)
        determinants = 1 + np.trace(paths, axis1=-2, axis2=-1) + det_p
        weight += np.sum(determinants[:, 0] * determinants[:, 1])
        visited += ids.size

    trace = np.exp(-beta * u / 2) * (weight / total)
    if not np.isfinite(trace) or trace <= 0:
        raise FloatingPointError("Invalid dimer partition sum")
    return float(trace), visited
