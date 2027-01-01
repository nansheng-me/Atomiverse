"""Checked restricted spatial coupled-cluster amplitude division on CPU."""

import numpy as np


def _real64(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real numeric data")
    return array.astype(np.float64, copy=False)


def update_amps(occupied, virtual, n1, n2):
    """Divide Hartree numerators by zero-shift orbital energy differences.

    Supply nonempty occupied and virtual energy vectors in Hartree and
    numerators in ia and ijab order. Return fresh, dimensionless float64
    arrays. Invalid inputs or denominators raise ValueError before division.
    A quotient outside the finite range raises FloatingPointError.
    """
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        occupied = _real64(occupied, "occupied")
        virtual = _real64(virtual, "virtual")
        if occupied.ndim != 1 or virtual.ndim != 1 or not occupied.size or not virtual.size:
            raise ValueError("occupied and virtual energies must be nonempty vectors")
        gaps = occupied[:, None] - virtual
        minimum, maximum = gaps.min(), gaps.max()
        if not np.isfinite(minimum) or not np.isfinite(maximum):
            raise ValueError("singles denominator is nonfinite")
        if maximum >= 0:
            raise ValueError("singles denominator must be negative")

        # Repeated pairs are allowed, so the smallest possible sum is attained.
        if not np.isfinite(minimum + minimum):
            raise ValueError("doubles denominator is nonfinite")

        n1 = _real64(n1, "n1")
        n2 = _real64(n2, "n2")

    o, v = gaps.shape
    if n1.shape != (o, v) or n2.shape != (o, o, v, v):
        raise ValueError("expected n1[o,v] and n2[o,o,v,v]")
    if not np.isfinite(n1).all() or any(not np.isfinite(panel).all() for panel in n2):
        raise ValueError("numerators must be finite")

    with np.errstate(over="raise", under="ignore"):
        t1 = np.divide(n1, gaps)
        # Broadcast ia and jb into ijab, then overwrite the sums with amplitudes.
        t2 = gaps[:, None, :, None] + gaps[None, :, None, :]
        np.divide(n2, t2, out=t2)
    return t1, t2
