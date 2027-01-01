"""CPU projection of Cartesian Γ force constants onto the acoustic sum rule."""

from fractions import Fraction

import numpy as np


def project_asr(phi):
    """Return the nearest translation-invariant force constants in Frobenius norm.

    Supply a finite, real, symmetric 3N by 3N matrix in atom-major xyz order,
    before mass weighting. The result is a new float64 matrix in the same units.
    Raise FloatingPointError if a projected entry exceeds the float64 range.
    """
    phi = np.asarray(phi)
    if phi.ndim != 2 or phi.shape[0] != phi.shape[1] or not phi.size or phi.shape[0] % 3:
        raise ValueError("Expected a nonempty square matrix of dimension 3N")
    if phi.dtype.kind not in "iuf":
        raise TypeError("Force constants must be real numbers")

    result = np.array(phi, dtype=np.float64, order="C", copy=True)
    peak = max(result.max(), -result.min())
    if not np.isfinite(peak):
        raise ValueError("Force constants must be finite")

    if not np.array_equal(phi, phi.T):
        raise ValueError("Force constants must be symmetric")

    n = result.shape[0] // 3
    # Each centering can double the peak, and symmetrization adds two entries.
    # Exact means avoid rounding a representable boundary value out of range.
    limit = np.finfo(np.float64).max
    exact = peak > limit / (8 * n)
    if exact:
        result = np.frompyfunc(Fraction, 1, 1)(result)

    blocks = result.reshape(n, 3, n, 3)
    # Right and left projection. The second mean includes the first correction.
    blocks -= blocks.mean(axis=2, keepdims=True)
    blocks -= blocks.mean(axis=0, keepdims=True)

    if exact:
        if max(result.max(), -result.min()) > limit:
            raise FloatingPointError("Projected force constants exceed the float64 range")
        return result.astype(np.float64)

    # Remove roundoff asymmetry so the result can itself be projected.
    result += result.T
    result *= 0.5
    return result
