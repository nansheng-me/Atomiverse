"""CPU static isothermal response of a finite Hermitian spin Hamiltonian."""

import numpy as np


class Kubo:
    """Diagonalize H0 once and rotate the Hermitian moments in complex double precision."""

    def __init__(self, h0, moments):
        h0 = np.asarray(h0, dtype=np.complex128)
        moments = np.asarray(moments, dtype=np.complex128)
        # Reject invalid inputs before restoring Hermiticity after the rotation.
        if not np.allclose(moments, moments.conj().swapaxes(1, 2), atol=2e-12, rtol=0):
            raise ArithmeticError("Expected Hermitian magnetic moments")
        energies, vectors = np.linalg.eigh(h0)
        self._energies = energies - energies[0]
        self._gaps = np.abs(np.subtract.outer(energies, energies))
        # Thermal weights amplify both norm errors and loss of conjugacy in U† M U.
        vectors /= np.linalg.norm(vectors, axis=0)
        rotated = vectors.conj().T @ moments @ vectors
        self._moments = (rotated + rotated.conj().swapaxes(1, 2)) * 0.5

    def susceptibility(self, beta):
        """Return d<M_i>/dB_j at zero probe field for inverse temperature beta."""
        p = np.exp(-beta * self._energies)
        p /= p.sum()

        # Equal energies include off-diagonal pairs within each multiplet.
        x = beta * self._gaps
        ratio = np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)
        kernel = beta * np.maximum.outer(p, p) * ratio

        # Center before contraction to avoid subtracting two large terms at low T.
        centered = self._moments.copy()
        means = centered.diagonal(axis1=1, axis2=2) @ p
        i = np.arange(p.size)
        centered[:, i, i] -= means[:, None]

        # Kmn = Knm. Combine conjugate transitions before large thermal weights
        # amplify roundoff in the imaginary part of the sum.
        chi = np.empty((3, 3), dtype=np.complex128)
        for j in range(3):
            products = centered * centered[j].conj()
            paired = (products + products.swapaxes(1, 2)) * 0.5
            chi[:, j] = np.einsum("imn,mn->i", paired, kernel)
        if not np.isfinite(chi).all() or np.max(np.abs(chi.imag)) > 2e-12:
            raise ArithmeticError("Expected a finite real static susceptibility")
        return chi.real
