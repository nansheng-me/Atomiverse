"""Spatial natural occupations of a real two-electron singlet on the CPU."""

import numpy as np


def natural_occupations(amplitudes):
    """Return descending occupations in electrons and one-particle entropy in nats.

    The real symmetric matrix gives normalized determinant amplitudes in
    orthonormal spatial orbitals, with alpha rows and beta columns.
    After validation, the SVD uses the symmetric part of the matrix.
    """
    a = np.asarray(amplitudes)
    if a.ndim != 2 or not a.size or a.shape[0] != a.shape[1]:
        raise ValueError("expected a nonempty square amplitude matrix")
    if a.dtype.kind not in "iuf":
        raise ValueError("amplitudes must be real numbers")
    a = np.asarray_chkfinite(a, dtype=np.float64)
    if abs(np.linalg.norm(a) ** 2 - 1) > 5e-13:
        raise ValueError("squared amplitudes must sum to one")
    if not np.allclose(a, a.T, rtol=0, atol=1e-12):
        raise ValueError("singlet amplitudes must be symmetric")

    # Skew noise cancels to first order only when both spins are summed.
    singlet = (a + a.T) / 2
    probabilities = np.linalg.svd(singlet, compute_uv=False) ** 2
    positive = probabilities[probabilities > 0]
    return 2 * probabilities, float(-positive @ np.log(positive))
