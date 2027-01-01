"""CPU simulation of a byte-limited, two-axis TDA-BSE matrix action."""

from math import isqrt
from operator import index

import numpy as np


def _positive(value):
    try:
        number = index(value)
    except TypeError as exc:
        raise ValueError("expected a positive integer") from exc
    if isinstance(value, bool) or number < 1:
        raise ValueError("expected a positive integer")
    return number


def tile_size(size, width, budget_bytes):
    """Largest square edge fitting two vector batches, a kernel tile and a product panel."""
    size, width, budget_bytes = map(_positive, (size, width, budget_bytes))
    available = budget_bytes // 8 - 2 * size * width
    if available < 1 + width:
        raise ValueError("budget cannot fit a single transition tile")
    return min(size, (isqrt(width * width + 4 * available) - width) // 2)


def tiles(size, edge):
    """Yield clipped, disjoint row and column slices in transition order."""
    size, edge = map(_positive, (size, edge))
    for p in range(0, size, edge):
        rows = slice(p, min(size, p + edge))
        for q in range(0, size, edge):
            yield rows, slice(q, min(size, q + edge))


def _runs(panel, m, v):
    """Split a panel into rectangular (occupied, virtual) runs, grouping complete bands."""
    start = panel.start
    while start < panel.stop:
        i, offset = divmod(start, v)
        remaining = panel.stop - start
        count = remaining // v if offset == 0 and remaining >= v else 1
        length = min(v - offset, remaining)
        end = start + count * length
        local = slice(start - panel.start, end - panel.start)
        yield local, slice(i, i + count), slice(m + offset, m + offset + length)
        start = end


def apply(eps, eri, w, nocc, x, spin, budget_bytes):
    """Return H X in Ha for real FP64 KS energies, bare and screened integrals and X[N,k]."""
    m = _positive(nocc)
    inputs = eps, eri, w, x
    for array in inputs:
        if not isinstance(array, np.ndarray) or array.dtype != np.float64:
            raise ValueError("expected real FP64 arrays")
    if eps.ndim != 1 or m >= eps.size or eri.shape != (eps.size,) * 4 or w.shape != eri.shape:
        raise ValueError("expected eps[n], eri and w[n,n,n,n], 0 < nocc < n")
    v = eps.size - m
    size = m * v
    if x.ndim != 2 or x.shape[0] != size or not isinstance(spin, str) or spin not in ("singlet", "triplet"):
        raise ValueError("expected X[N,k] and singlet or triplet")
    width = x.shape[1]
    edge = tile_size(size, width, budget_bytes)
    for array in inputs:
        if np.ma.is_masked(array):
            raise ValueError("masked entries are not valid inputs")
        if not np.isfinite(array.min()) or not np.isfinite(array.max()):
            raise ValueError("expected finite inputs")
    if eps[m:].min() <= eps[:m].max():
        raise ValueError("positive occupied-to-empty gaps required")

    trials = np.empty(x.shape)
    trials[:] = x
    output = np.empty(x.shape)
    output.fill(0)
    kernel = np.empty((edge, edge))
    product = np.empty((edge, width))
    direct = w.swapaxes(1, 2)  # ijab -> iajb, a view on the host
    for rows, cols in tiles(size, edge):
        nr, nc = rows.stop - rows.start, cols.stop - cols.start
        for r, i, a in _runs(rows, m, v):
            for c, j, b in _runs(cols, m, v):
                indices = i, a, j, b
                screened = direct[indices]
                # Split each axis in place. No gather or second kernel buffer.
                block = kernel[r, c].reshape(screened.shape, copy=False)
                if spin == "singlet":
                    np.multiply(eri[indices], 2.0, out=block)
                    block -= screened
                else:
                    np.negative(screened, out=block)
        if rows == cols:
            for d in range(nr):
                occ, virt = divmod(rows.start + d, v)
                kernel[d, d] += eps[m + virt] - eps[occ]
        panel = product[:nr]
        np.matmul(kernel[:nr, :nc], trials[cols], out=panel)
        output[rows] += panel
    return output
