"""Full complex plane-wave transforms on a periodic grid, simulated on CPU."""

from math import prod
from numbers import Integral

import numpy as np
from scipy import fft


def _integer(value):
    # NumPy durations and Python booleans also satisfy Integral.
    if not isinstance(value, Integral) or isinstance(value, (bool, np.timedelta64)):
        raise ValueError("expected integer grid dimensions and modes")
    return int(value)


class WaveFFT:
    """Cache the x-fastest slots of distinct (h, k, l) modes on an (nx, ny, nz) grid."""

    def __init__(self, dimensions, modes):
        dims = tuple(map(_integer, dimensions))
        if len(dims) != 3 or any(n <= 0 for n in dims):
            raise ValueError("expected three positive integer dimensions (nx, ny, nz)")
        self._mesh = dims[::-1]
        # Preserve mixed signed and unsigned scalars that would promote to float64.
        indices = np.asarray(modes, dtype=None if isinstance(modes, np.ndarray) else object)
        if indices.ndim != 2 or indices.shape[1] != 3 or indices.dtype.kind not in "iuO":
            raise ValueError("expected an (M, 3) array of integer modes")
        if indices.dtype.kind == "O":
            indices = np.fromiter(map(_integer, indices.flat), dtype=object).reshape(indices.shape)
        # Wrap wide integers before ravel_multi_index narrows them to signed indices.
        if not np.can_cast(indices.dtype, np.intp):
            indices = (indices % np.asarray(dims, dtype=indices.dtype)).astype(np.intp)
        self._slots = np.ravel_multi_index(indices.T[::-1], self._mesh, mode="wrap")
        if np.unique(self._slots).size != self._slots.size:
            raise ValueError("modes must occupy distinct slots after wrapping")

    def scatter(self, coefficients):
        """Place (bands, modes) coefficients into a zero-filled (bands, points) grid."""
        c = np.asarray(coefficients, dtype=np.complex128)
        if c.ndim != 2 or c.shape[1] != self._slots.size:
            raise ValueError("expected coefficients of shape (bands, modes)")
        grid = np.zeros((len(c), prod(self._mesh)), dtype=np.complex128)
        grid[:, self._slots] = c
        return grid

    def synthesize(self, coefficients):
        """Evaluate the unscaled positive-phase sum, returning (bands, points)."""
        grid = self.scatter(coefficients)
        fields = fft.ifftn(grid.reshape(len(grid), *self._mesh), axes=(1, 2, 3), norm="forward", overwrite_x=True)
        return fields.reshape(grid.shape)

    def project(self, fields):
        """Project (bands, points) onto the input modes with a factor of 1/N."""
        f = np.asarray(fields, dtype=np.complex128)
        if f.ndim != 2 or f.shape[1] != prod(self._mesh):
            raise ValueError("expected fields of shape (bands, points)")
        spectrum = fft.fftn(f.reshape(len(f), *self._mesh), axes=(1, 2, 3))
        coefficients = spectrum.reshape(f.shape)[:, self._slots]
        coefficients *= 1.0 / f.shape[1]
        return coefficients
