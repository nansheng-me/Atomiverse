"""Real, unpreconditioned coupled-cluster Jacobian actions for a Hubbard dimer."""

import numpy as np


def _coordinates(values, *, columns=False):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError("Expected real numeric coordinates")
    if array.shape != (3,) and not (columns and array.ndim == 2 and array.shape[0] == 3):
        raise ValueError("Expected three coordinates per vector")
    return np.asarray_chkfinite(array, dtype=np.float64, order="C")


class DimerJacobian:
    """Cache transformed Hamiltonian terms for real (alpha, beta, double) amplitudes.

    Hopping, site energy difference and onsite repulsion are in Hartree.
    Probes are dimensionless vectors of shape (3,) or columns of shape (3, n).
    """

    def __init__(self, amplitudes, *, hopping=-0.5, delta=0.75, repulsion=2.0):
        a, b, d = _coordinates(amplitudes)
        k, gap, u = _coordinates((hopping, delta, repulsion))
        h = np.array([[u, k, k, 0], [k, gap, 0, k], [k, 0, gap, k], [0, k, k, 2 * gap + u]])
        t = np.zeros((4, 4))
        t[1:, 0] = a, b, d
        t[3, 1:3] = b, a
        # The only nonzero entry of T²/2 is the disconnected double.
        even = np.eye(4)
        even[3, 0] = a * b
        hbar = (even - t) @ h @ (even + t)
        self._block = hbar[1:, 1:]
        self._energy, self._ga, self._gb = hbar[:3, 0]

    def right(self, v):
        """Return J v in Hartree, preserving the probe shape."""
        v = _coordinates(v, columns=True)
        result = self._block @ v - self._energy * v
        # X(v) also promotes single residuals to the double.
        result[2] -= self._gb * v[0] + self._ga * v[1]
        return result

    def left(self, weights):
        """Return Jᵀ weights in Hartree, preserving the probe shape."""
        w = _coordinates(weights, columns=True)
        result = self._block.T @ w - self._energy * w
        result[0] -= self._gb * w[2]
        result[1] -= self._ga * w[2]
        return result
