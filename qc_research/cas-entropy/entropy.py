"""CPU entanglement entropy for a pure state in a product basis."""

import math

import numpy as np
from scipy.special import entr


def bipartite_entropy(C):
    """Return the von Neumann entropy in nats for amplitudes C[a, b].

    Require a nonempty float64 or complex128 matrix in an orthonormal
    product basis. The squared norm must be within 1e-12 of unity.
    """
    c = np.asarray(C)
    if c.ndim != 2 or not c.size:
        raise ValueError("Expected a nonempty matrix of bipartite amplitudes")
    if c.dtype not in (np.float64, np.complex128):
        raise TypeError("Amplitudes must have dtype float64 or complex128")
    if not np.isfinite(c).all():
        raise ValueError("Amplitudes must be finite")
    # Swapping the subsystems preserves the spectrum. Avoid long row reductions.
    if c.shape[0] < c.shape[1]:
        c = c.T
    with np.errstate(over="ignore"):
        norm_squared = float(np.sum(np.abs(c) ** 2, dtype=np.longdouble))
    if not math.isclose(norm_squared, 1.0, abs_tol=1e-12, rel_tol=0):
        raise ValueError("The squared norm must be within 1e-12 of unity")

    weights = np.linalg.svd(c, compute_uv=False) ** 2
    # Use the trace for the largest weight, where subtraction loses the least precision.
    weights[0] = norm_squared - weights[1:].sum()
    entropy = float(entr(weights).sum())
    if not math.isfinite(entropy):
        raise ArithmeticError("Nonfinite Schmidt entropy")
    return entropy
