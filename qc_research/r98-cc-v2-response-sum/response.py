"""Static singlet charge response of a half-filled Hubbard dimer on the CPU."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Spectrum:
    """Increasing energies (eV), transformed operators and their dual eigenbases."""

    energies: np.ndarray
    bras: np.ndarray
    kets: np.ndarray
    h_bar: np.ndarray
    q_bar: np.ndarray
    s_plus: np.ndarray
    s_minus: np.ndarray

    def contributions(self):
        """Return the two excited-state terms in d<Q>/dF (1/eV)."""
        gaps = self.energies[1:] - self.energies[0]
        if not np.all(gaps > 0):
            raise ValueError("Excitation gaps must be positive")
        forward = self.bras[0] @ self.q_bar @ self.kets[:, 1:]
        reverse = self.bras[1:] @ (self.q_bar @ self.kets[:, 0])
        return 2 * forward * reverse / gaps


def solve(t: float, u: float, b: float) -> Spectrum:
    """Solve the dimer at zero field for hopping t, repulsion u and bias b in eV."""
    if not np.isfinite([t, u, b]).all() or t <= 0:
        raise ValueError("Expected finite energies and positive hopping")
    # Ordered singlets g², (gu + ug)/sqrt(2), u².
    q = np.sqrt(2.0) * np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    h = np.diag([u / 2 - 2 * t, u, u / 2 + 2 * t]) + b * q
    h[0, 2] = h[2, 0] = u / 2

    energies, vectors = np.linalg.eigh(h)
    tol = 64 * np.finfo(float).eps
    if not np.isfinite(energies).all():
        raise ValueError("Expected finite real singlet roots")
    if np.any(np.diff(energies) <= tol * np.max(np.abs(energies))):
        raise ValueError("Singlet roots are numerically unresolved")

    c = vectors[:, 0]
    if abs(c[0]) <= tol:
        raise ValueError("Ground state has negligible reference weight")
    x, y = c[1:] / c[0]
    # Subtract the disconnected double. T cubed vanishes in this space.
    cluster = np.array([[0, 0, 0], [x, 0, 0], [y - x**2 / 2, x, 0]])
    even = np.eye(3) + (cluster @ cluster) / 2
    s_plus, s_minus = even + cluster, even - cluster
    h_bar = s_minus @ h @ s_plus
    q_bar = s_minus @ q @ s_plus

    bras = vectors.conj().T @ s_plus
    kets = s_minus @ vectors
    if not np.allclose(bras @ kets, np.eye(3), rtol=0, atol=1e-12):
        raise ValueError("Singlet eigenvectors are not biorthonormal")
    return Spectrum(energies, bras, kets, h_bar, q_bar, s_plus, s_minus)
