"""Length-gauge transitions between simple real roots of a similarity transform."""

import numpy as np
from scipy.linalg import eig

ATOL = 1e-12


def transform(h, dipoles, s):
    """Transform H and a Cartesian dipole stack by S in a single linear solve."""
    h, dipoles, s = (np.asarray_chkfinite(x, dtype=np.complex128) for x in (h, dipoles, s))
    if h.ndim != 2 or h.shape[0] != h.shape[1] or h.shape[0] < 2 or s.shape != h.shape:
        raise ValueError("H and S must be matching square matrices with at least two states")
    if dipoles.shape != (3, *h.shape):
        raise ValueError("expected three dipoles with the same shape as H")
    n = h.shape[0]
    rhs = np.hstack((h @ s, *(dipoles @ s)))
    blocks = np.linalg.solve(s, rhs).reshape(n, 4, n).transpose(1, 0, 2)
    return blocks[0], np.ascontiguousarray(blocks[1:])


def solve(a):
    """Return ascending energies (Ha), left bras as rows and right kets as columns."""
    roots, left, right = eig(a, left=True, right=True)
    order = roots.real.argsort()
    energies = roots.real[order]
    if not np.isfinite(roots).all() or np.any(abs(roots.imag) > ATOL):
        raise ValueError("expected finite real roots")
    if np.any(np.diff(energies) <= ATOL):
        raise ValueError("simple roots required")

    bras = left[:, order].conj().T
    kets = right[:, order]
    overlaps = np.einsum("ij,ji->i", bras, kets)
    if not np.isfinite(overlaps).all() or np.any(abs(overlaps) <= ATOL):
        raise ValueError("ill-conditioned left/right overlap")
    bras /= overlaps[:, None]
    if not np.allclose(bras @ kets, np.eye(len(energies)), rtol=0, atol=ATOL):
        raise ValueError("left and right roots are not biorthonormal")
    if not np.allclose(a @ kets, kets * energies, rtol=0, atol=ATOL):
        raise ValueError("right eigenvector residual exceeds tolerance")
    if not np.allclose(bras @ a, energies[:, None] * bras, rtol=0, atol=ATOL):
        raise ValueError("left eigenvector residual exceeds tolerance")
    return energies, bras, kets


def transitions(energies, bras, kets, dipoles):
    """Return gaps (Ha), complex Cartesian products ((e a0)^2) and strengths.

    Supply a 1D vector of ascending energies, one per biorthonormal bra row
    and ket column, and dipoles in the same basis.
    """
    energies = np.asarray(energies)
    if (
        energies.ndim != 1
        or bras.ndim != 2
        or kets.ndim != 2
        or bras.shape[0] != energies.size
        or kets.shape[1] != energies.size
    ):
        raise ValueError("expected a 1D energy vector with one entry per bra row and ket column")
    gaps = energies[1:] - energies[0]
    forward = ((bras[0] @ dipoles) @ kets[:, 1:]).T
    reverse = bras[1:] @ (dipoles @ kets[:, 0]).T
    weights = forward * reverse
    strengths = (2 / 3) * gaps * weights.sum(axis=1)
    for values in (gaps, weights, strengths):
        if not np.isfinite(values).all() or np.any(abs(values.imag) > ATOL):
            raise ValueError("nonfinite or complex transition observable")
    return gaps, weights, strengths.real
