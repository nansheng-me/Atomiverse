"""Transverse spin-lowering response of a periodic six-site Stoner model."""

from operator import index

import numpy as np
from scipy.optimize import brentq

_SITES = 6
_HOPPING = 0.25
_U = 4.0
_UP = np.arange(-1, 2)
_M = _UP.size / _SITES


class SpinFlipLadder:
    """Prepare the bare flips for momentum q = 2π q_index / 6."""

    def __init__(self, q_index: int):
        # Fold opposite momenta onto the same cosine to preserve degeneracies.
        n = np.arange(_SITES)
        k = 2 * np.pi * np.minimum(n, _SITES - n) / _SITES
        band = -2 * _HOPPING * np.cos(k)
        final = (_UP + index(q_index) % _SITES) % _SITES
        gaps = _U * _M + (band[final] - band[_UP])
        self._gaps, counts = np.unique(gaps, return_counts=True)
        self._strengths = counts / _SITES

    def solve(self, vertex: float) -> tuple[np.ndarray, np.ndarray]:
        """Return ascending visible poles (eV) and per-site weights for real J > 0 (eV)."""
        if np.iscomplexobj(vertex):
            raise ValueError("The ladder vertex must be real")
        vertex = float(vertex)
        if not np.isfinite(vertex) or vertex <= 0:
            raise ValueError("The ladder vertex must be finite and positive")

        gaps = self._gaps

        def denominator(omega):
            return 1 - vertex * (self._strengths @ np.reciprocal(gaps - omega))

        # The rank-one attraction can lower the smallest gap by at most J m.
        left = gaps[0] - vertex * _M - 1e-12
        energies = np.empty_like(gaps)
        weights = np.empty_like(gaps)
        for i, gap in enumerate(gaps):
            right = np.nextafter(gap, -np.inf)
            pole = brentq(denominator, left, right, xtol=1e-14, rtol=1e-14)
            energies[i] = pole
            # Shared offsets cancel the pole error in the uniform weight.
            inverse_offsets = np.reciprocal(gaps - pole)
            chi0 = self._strengths @ inverse_offsets
            slope = self._strengths @ (inverse_offsets**2)
            weights[i] = chi0**2 / slope
            left = np.nextafter(gap, np.inf)
        return energies, weights
