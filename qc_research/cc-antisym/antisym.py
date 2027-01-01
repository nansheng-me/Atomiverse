"""Exchange defects of dimensionless spin-orbital doubles on the CPU."""

from typing import NamedTuple

import numpy as np

ATOL = 1e-12


class Defects(NamedTuple):
    """Maximum absolute errors over the entire input, before projection."""

    occupied: float
    virtual: float
    double: float
    repeated_occupied: float
    repeated_virtual: float

    def assert_valid(self) -> None:
        """Require each dimensionless defect to be at most ATOL, with zero relative tolerance."""
        for name, value in self._asdict().items():
            if not value <= ATOL:
                raise AssertionError(f"{name} defect {value!r} exceeds {ATOL}")


def defects(t2: np.ndarray) -> Defects:
    """Inspect a finite float64 tensor of shape (o, o, v, v) without modifying it."""
    if not isinstance(t2, np.ndarray) or np.ma.isMaskedArray(t2) or t2.dtype != np.float64:
        raise TypeError("expected an unmasked float64 NumPy array")
    if t2.ndim != 4 or 0 in t2.shape or t2.shape[::2] != t2.shape[1::2]:
        raise ValueError("expected nonempty occupied and virtual pairs of shape (o, o, v, v)")

    # Permute the full views first so the occupied exchange can cross slab boundaries.
    ij = t2.swapaxes(0, 1)
    ab = t2.swapaxes(2, 3)
    both = t2.transpose(1, 0, 3, 2)
    work = np.empty(t2.shape[1:], dtype=np.float64)
    occupied = virtual = double = repeated_occupied = repeated_virtual = 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        for i, slab in enumerate(t2):
            np.add(slab, ij[i], out=work)
            peak = np.abs(work, out=work).max()
            # The sum visits every entry. A nonfinite operand always propagates to this maximum.
            if not np.isfinite(peak):
                raise ValueError("nonfinite amplitude or occupied exchange overflow")
            occupied = max(occupied, peak)
            np.add(slab, ab[i], out=work)
            virtual = max(virtual, np.abs(work, out=work).max())
            np.subtract(slab, both[i], out=work)
            double = max(double, np.abs(work, out=work).max())
            repeated_occupied = max(repeated_occupied, np.abs(slab[i], out=work[0]).max())
            diagonal = slab.diagonal(axis1=1, axis2=2)
            repeated_virtual = max(repeated_virtual, np.abs(diagonal, out=work[:, 0]).max())
    if not np.isfinite(virtual) or not np.isfinite(double):
        raise ValueError("exchange overflow")
    return Defects(occupied, virtual, double, repeated_occupied, repeated_virtual)
