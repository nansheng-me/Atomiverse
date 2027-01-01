"""Infinite-projection forward walking for a one-dimensional oscillator."""

from math import isfinite

import numpy as np
from scipy.special import roots_hermite

_Z, _WEIGHTS = roots_hermite(64)
_Z2 = np.square(_Z)
_MEAN_Z2 = np.average(_Z2, weights=_WEIGHTS)


def moments(alpha: float, omega: float) -> tuple[float, float, float]:
    """Return mixed and descendant-weighted ⟨x²⟩ and their signed difference."""
    if not (isfinite(alpha) and alpha > 0 and isfinite(omega) and omega > 0):
        raise ValueError("alpha and omega must be finite and positive")

    q = 0.5 * alpha + 0.5 * omega
    mixed = _MEAN_Z2 / q
    # The descendant factor ψ₀/ψT turns ψT ψ₀ into ψ₀² after normalization.
    weights = _WEIGHTS * np.exp((0.5 * (alpha - omega) / q) * _Z2)
    pure = np.average(_Z2, weights=weights) / q
    return mixed, pure, mixed - pure
