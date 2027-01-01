"""CPU integrals of isolated Gaussian and Lorentzian spectral lines."""

import math

import numpy as np
from scipy.stats import cauchy, norm


def line_area(profile, center, width, strength, lower, upper):
    """Integrate one line over finite windows, in units of total strength.

    Use one coordinate unit for center, width and both bounds. Width is the
    Gaussian standard deviation or Lorentzian half-width at half maximum.
    The function converts scalar line parameters to float64 before validation.
    Each bound must be finite before broadcasting, even for empty batches.
    If the bounds broadcast to shape (), return a Python float. This includes
    scalar bounds and pairs of zero-dimensional NumPy arrays. For any other
    broadcast shape, return a float64 array of that shape.
    """
    if profile == "gaussian":
        distribution = norm
    elif profile == "lorentzian":
        distribution = cauchy
    else:
        raise ValueError("profile must be 'gaussian' or 'lorentzian'")
    center, width, strength = map(float, (center, width, strength))
    if not all(map(math.isfinite, (center, width, strength))) or width <= 0:
        raise ValueError("line parameters must be finite and width must be positive")

    lower = np.asarray_chkfinite(lower, dtype=np.float64)
    upper = np.asarray_chkfinite(upper, dtype=np.float64)
    if np.any(lower > upper):
        raise ValueError("window bounds must satisfy lower <= upper")
    bounds = np.stack(np.broadcast_arrays(lower, upper), axis=-1)

    # Retry only overflowing differences, which must have opposite-sign operands.
    # A genuinely unrepresentable quotient is a limiting CDF argument.
    with np.errstate(over="ignore"):
        offsets = bounds - center
        overflow = np.isinf(offsets)
        t = offsets / width
        if overflow.any():
            t[overflow] = bounds[overflow] / width - center / width

    # Reflect right-hand windows so both profiles retain small tail probabilities.
    right = t[..., 0] >= 0
    t[right] = -t[right, ::-1]
    probabilities = distribution.cdf(t)
    area = (probabilities[..., 1] - probabilities[..., 0]) * strength
    return area.item() if area.ndim == 0 else area
