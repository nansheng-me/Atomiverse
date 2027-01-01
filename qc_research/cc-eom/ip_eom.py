"""Paired left and right eigenvectors of a real dense IP-EOM model."""

import numpy as np
from scipy.linalg import eig


def solve(jacobian):
    """Return ascending energies (Ha), left and right columns for a Jacobian in Ha.

    The real spectrum must be simple. Right columns have unit Euclidean norm
    and each left column has unit signed overlap with its right partner.
    """
    matrix = np.asarray(jacobian)
    if (
        matrix.ndim != 2
        or not matrix.size
        or matrix.shape[0] != matrix.shape[1]
        or np.iscomplexobj(matrix)
        or (matrix.dtype == object and any(map(np.iscomplexobj, matrix.flat)))
    ):
        raise ValueError("expected a nonempty real square Jacobian")

    roots, left, right = eig(matrix.astype(np.float64, copy=False), left=True, right=True)
    if not np.isfinite(roots).all() or np.any(roots.imag):
        raise ValueError("expected finite real IP roots")
    order = roots.real.argsort()
    energies = roots.real[order]
    if np.any(energies[1:] == energies[:-1]):
        raise ValueError("expected distinct IP roots")

    left = left[:, order]
    right = right[:, order]
    right /= np.linalg.norm(right, axis=0)
    left /= np.linalg.norm(left, axis=0)
    overlap = np.einsum("ij,ij->j", left, right)
    if not np.isfinite(overlap).all() or np.any(np.abs(overlap) < 1e-7):
        raise ValueError("unstable left/right IP overlap")
    left /= overlap
    return energies, left, right
