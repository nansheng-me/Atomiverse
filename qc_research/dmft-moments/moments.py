"""CPU diagnostics for sampled matrix Green functions on a signed Matsubara grid."""

from typing import NamedTuple

import numpy as np


class Diagnostics(NamedTuple):
    """Moments in eV**r, spectral matrices, minima and reflection error in 1/eV, worst frequency in eV."""

    moments: np.ndarray
    spectral: np.ndarray
    min_eigenvalues: np.ndarray
    worst_frequency: float
    reflection_error: float


def diagnose(omega, green) -> Diagnostics:
    """Recover M0, M1 and M2 from four positive tail frequencies and check every sample.

    Supply distinct signed pairs of real frequencies (eV) in any order and G(iω)
    of shape (frequency, orbital, orbital) in 1/eV. Spectral results keep input order.
    """
    w = np.asarray(omega)
    if w.ndim != 1 or w.dtype.kind not in "fiu":
        raise ValueError("expected a finite real frequency vector")
    w = np.asarray_chkfinite(w, dtype=np.float64)
    g = np.asarray_chkfinite(green, dtype=np.complex128)
    if g.ndim != 3 or g.shape[0] != w.size or not g.shape[1] or g.shape[1] != g.shape[2]:
        raise ValueError("expected one nonempty square matrix per frequency")

    order = np.argsort(w)
    grid = w[order]
    if w.size < 8 or np.any(grid == 0) or not np.array_equal(grid, -grid[::-1]):
        raise ValueError("need at least four nonzero frequency pairs")
    if np.any(grid[1:] == grid[:-1]):
        raise ValueError("frequencies must be distinct")

    # Spread the fit across the upper tail, retaining at least four candidates.
    first = min(np.searchsorted(grid, grid[-1] / 3), w.size - 4)
    tail = order[np.linspace(first, w.size - 1, 4, dtype=int)]
    high = w[tail]
    vandermonde = np.vander((high[0] / high) ** 2, increasing=True)
    eps = np.finfo(float).eps
    if np.linalg.cond(vandermonde) > 1 / np.sqrt(eps):
        raise ValueError("ill-conditioned frequency tail")

    adjoint = g.conj().swapaxes(-1, -2)
    half = w.size // 2
    reflection = np.max(np.abs(g[order[:half]] - adjoint[order[half:][::-1]]))
    spectral = (adjoint - g) * (np.sign(w) / 2j)[:, None, None]
    minima = np.linalg.eigvalsh(spectral)[:, 0]

    # Solve only for the intercept and slope weights of the cubic interpolant.
    intercept, slope = np.linalg.solve(vandermonde.T, np.eye(4, 2)).T
    scale = high[:, None, None]
    even = scale * spectral[tail]
    odd = -(scale**2) * (g[tail] + adjoint[tail]) / 2
    m2_weights = -(high[0] ** 2) * slope
    if eps * np.abs(m2_weights).sum() * np.max(np.abs(even)) > 1e-8:
        raise ValueError("unresolved M2: use lower or better separated tail frequencies")

    # A constant has zero slope. Subtract it before applying the large M2 weights.
    moments = np.stack(
        (
            np.einsum("f,fij->ij", intercept, even),
            np.einsum("f,fij->ij", intercept, odd),
            np.einsum("f,fij->ij", m2_weights, even - even[0]),
        )
    )
    if not (np.isfinite(moments).all() and np.isfinite(minima).all() and np.isfinite(reflection)):
        raise ValueError("nonfinite diagnostic result")
    return Diagnostics(moments, spectral, minima, float(w[minima.argmin()]), float(reflection))
