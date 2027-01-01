"""Local Green function of a single semicircular band on the CPU."""

import numpy as np


def green(z, half_bandwidth):
    """Return G(z) in inverse eV as complex128, preserving the shape of z.

    Both the nonreal energy z and the positive scalar half-bandwidth D = 2t
    are in eV. Raise ValueError for nonfinite inputs or real-axis energies.
    """
    width = np.asarray(half_bandwidth)
    if width.ndim or width.dtype.kind not in "iuf" or not 0 < float(width) < np.inf:
        raise ValueError("half_bandwidth must be a finite positive real scalar in eV")
    d = float(width)
    z = np.asarray_chkfinite(z, dtype=np.complex128)
    if np.any(z.imag == 0):
        raise ValueError("z must lie off the real axis")

    # Leave headroom for z ± D, the sum, and complex division near float64 max.
    limit = np.finfo(np.float64).max / 8
    factor = np.where((abs(z.real) > limit) | (abs(z.imag) > limit) | (d > limit), 0.125, 1.0)
    # Reflect before scaling can round a tiny imaginary part to zero.
    lower = z.imag < 0
    z = np.where(lower, z.conj(), z) * factor
    d = d * factor
    denominator = z + np.sqrt(z - d) * np.sqrt(z + d)
    return 2 * factor / np.where(lower, denominator.conj(), denominator)
