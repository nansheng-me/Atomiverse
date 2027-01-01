"""Four-state exchange and Dzyaloshinskii–Moriya covariance for one ordered bond."""

from decimal import Decimal
from numbers import Real

import numpy as np

_WEIGHTS = np.array([0.25, -0.25, -0.25, 0.25])
_CYCLIC = np.array([5, 6, 1])  # yz, zx, xy
_REVERSE = np.array([7, 2, 3])  # zy, xz, yx


def exchange_covariance(energy_covariance):
    """Propagate a real 36×36 energy covariance (meV²) to joint (J, D) covariance.

    Use row-major Cartesian pairs and signs (++,+-,-+,--). The first nine
    outputs are J in the same pair order, followed by D_x, D_y, D_z for
    +D · (S_i × S_j). The symmetric PSD input may be singular. Object arrays
    of real numbers are valid. Complex, structured, temporal and text inputs
    raise ValueError before conversion to float64.
    """
    covariance = np.asarray(energy_covariance)
    if covariance.shape != (36, 36):
        raise ValueError("Expected a real 36×36 energy covariance")
    if covariance.dtype == object:
        # NumPy registers timedelta64 as a Real despite its time units.
        real = all(
            isinstance(value, (Real, Decimal, np.bool_)) and not isinstance(value, np.timedelta64)
            for value in covariance.flat
        )
    else:
        real = np.can_cast(covariance.dtype, np.float64, casting="same_kind")
    if not real:
        raise ValueError("Energy covariance entries must be real numbers")
    covariance = np.ascontiguousarray(covariance, dtype=np.float64)
    if not np.isfinite(covariance).all():
        raise ValueError("Energy covariance must be finite")

    # Contract both sign axes while keeping every pair of quartets.
    joint = np.empty((12, 12))
    quartets = covariance.reshape(9, 4, 9, 4)
    joint[:9, :9] = _WEIGHTS @ (quartets @ _WEIGHTS)
    # Halve first so opposite signs cannot overflow an intermediate difference.
    joint[9:, :9] = 0.5 * joint[_CYCLIC, :9] - 0.5 * joint[_REVERSE, :9]
    joint[:, 9:] = 0.5 * joint[:, _CYCLIC] - 0.5 * joint[:, _REVERSE]
    return joint
