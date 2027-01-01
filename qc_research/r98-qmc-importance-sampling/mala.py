"""Batched Metropolis-adjusted Langevin moves for the hydrogen 1s density."""

from math import isfinite, sqrt

import numpy as np


class HydrogenMALA:
    """Start W walkers at Cartesian positions (W, 3) in bohr, with variance h in bohr²."""

    def __init__(self, positions, h, delta=1 / 8):
        self._h = float(h)
        self._delta = float(delta)
        if not isfinite(self._h) or self._h <= 0 or not isfinite(self._delta) or self._delta <= 0:
            raise ValueError("h and delta must be finite and positive")
        self._sigma = sqrt(self._h)
        self._x = np.array(positions, dtype=np.float64, order="C", copy=True)
        if self._x.ndim != 2 or self._x.shape[1] != 3 or not self._x.size or not np.isfinite(self._x).all():
            raise ValueError("positions must be a nonempty finite (W, 3) array")
        self._r, self._b = self._fields(self._x)

    def _fields(self, x):
        limits = np.finfo(np.float64)
        delta = self._delta
        unit = None
        if delta < limits.tiny:
            # Count subnormal coordinates in units of the smallest float64.
            # Round the radius back to that grid only after computing the drift.
            small = (np.abs(x) < limits.tiny).all(axis=1)
            unit = np.where(small, limits.smallest_subnormal, 1.0)
            x = x / unit[:, None]
            delta = delta / unit
        r = np.hypot.reduce(x, axis=1)
        b = -x / np.maximum(r, delta)[:, None]
        if unit is not None:
            np.rint(r, out=r, where=small)
            r *= unit
        return r, b

    @property
    def positions(self):
        """Snapshot of the current Cartesian positions in bohr."""
        return self._x.copy()

    @property
    def radii(self):
        """Snapshot of distances from the nucleus in bohr."""
        return self._r.copy()

    @property
    def drift(self):
        """Snapshot of the limited proposal drift in inverse bohr."""
        return self._b.copy()

    def step(self, normal, uniform):
        """Use (W, 3) standard normals and W uniforms in [0, 1). Return mask and raw log ratios."""
        normal = np.asarray(normal, dtype=np.float64)
        uniform = np.asarray(uniform, dtype=np.float64)
        if normal.shape != self._x.shape or not np.isfinite(normal).all():
            raise ValueError("supply one finite standard normal vector per walker")
        if uniform.shape != self._r.shape or not ((uniform >= 0) & (uniform < 1)).all():
            raise ValueError("supply one uniform in [0, 1) per walker")

        y = self._x + self._h * self._b + self._sigma * normal
        r, b = self._fields(y)
        # Factor |b_y|² - |b_x|² before combining the two Gaussian terms.
        offset = y - self._x + (0.5 * self._h) * (b - self._b)
        ratio = -2 * (r - self._r) - np.einsum("ij,ij->i", offset, b + self._b)
        log_u = np.log(uniform, where=uniform > 0, out=np.full_like(uniform, -np.inf))
        accepted = log_u < np.minimum(0, ratio)
        np.copyto(self._x, y, where=accepted[:, None])
        np.copyto(self._r, r, where=accepted)
        np.copyto(self._b, b, where=accepted[:, None])
        return accepted, ratio
