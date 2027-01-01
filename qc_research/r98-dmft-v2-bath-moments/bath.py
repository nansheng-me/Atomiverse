"""Complex hybridization of a finite noninteracting bath (eV, μ = 0)."""

import numpy as np


def _hermitian_tolerance(matrix):
    scale = max(1.0, np.hypot.reduce(np.abs(matrix).ravel()))
    tolerance = 64 * np.finfo(float).eps * scale
    if not np.isfinite(tolerance) or np.linalg.norm(matrix - matrix.conj().T) > tolerance:
        raise ValueError("expected a Hermitian matrix")
    return tolerance


def _frequencies(z):
    z = np.asarray_chkfinite(z, dtype=np.complex128)
    if z.ndim != 1 or not z.size or np.any(z.imag == 0):
        raise ValueError("expected a nonempty vector of nonreal frequencies")
    return z


class Bath:
    """Factor one Hermitian PSD residue (eV²) per real pole energy (eV)."""

    def __init__(self, energies, residues):
        energies = np.asarray(energies)
        if energies.ndim != 1 or not energies.size or energies.dtype.kind not in "iuf":
            raise ValueError("expected a nonempty vector of real energies")
        energies = np.asarray_chkfinite(energies, dtype=np.float64)
        blocks = np.asarray_chkfinite(residues, dtype=np.complex128)
        if blocks.ndim != 3 or not blocks.shape[1] or blocks.shape != (energies.size, blocks.shape[1], blocks.shape[1]):
            raise ValueError("expected one square residue per energy")

        factors = []
        for block in blocks:
            tol = _hermitian_tolerance(block)
            values, vectors = np.linalg.eigh(block)
            if values[0] < -tol:
                raise ValueError("residue must be positive semidefinite")
            keep = values > tol
            v = vectors[:, keep] * np.sqrt(values[keep])
            if not np.allclose(v @ v.conj().T, block, atol=tol, rtol=0):
                raise ArithmeticError("residue reconstruction failed")
            factors.append(v)
        self._energy = np.repeat(energies, [v.shape[1] for v in factors])
        self._v = np.ascontiguousarray(np.concatenate(factors, axis=1))

    @property
    def rank(self):
        """Total number of retained bath columns, counting each pole separately."""
        return self._energy.size

    def hybridization(self, z):
        """Return Δ in eV, shape (frequency, orbital, orbital), for nonreal z in eV."""
        z = _frequencies(z)
        v = self._v
        result = np.empty((z.size, len(v), len(v)), dtype=np.complex128)
        adjoint = v.conj().T
        # Bound temporary weighted couplings to about 8 MiB or one frequency.
        batch = max(1, (8 << 20) // max(1, v.nbytes))
        for start in range(0, z.size, batch):
            part = slice(start, start + batch)
            weights = 1 / (z[part, None] - self._energy)
            result[part] = (v * weights[:, None, :]) @ adjoint
        return result

    def moments(self):
        """Return the three matrices M[k] in eV^(k+2), k = 0, 1, 2."""
        powers = self._energy ** np.arange(3)[:, None]
        return (self._v * powers[:, None, :]) @ self._v.conj().T

    def projected_hybridization(self, z, h):
        """Recover Δ(z) in eV by projecting the resolvent for impurity h (eV)."""
        z = _frequencies(z)
        h = np.asarray_chkfinite(h, dtype=np.complex128)
        d = len(self._v)
        if h.shape != (d, d):
            raise ValueError("impurity dimension must match the residues")
        _hermitian_tolerance(h)
        extended = np.block([[h, self._v], [self._v.conj().T, np.diag(self._energy)]])
        identity = np.eye(len(extended), dtype=np.complex128)
        columns = identity[:, :d]
        result = np.empty((z.size, d, d), dtype=np.complex128)
        for i, frequency in enumerate(z):
            solution = np.linalg.solve(frequency * identity - extended, columns)
            g, x = solution[:d], solution[d:]
            # Solve ΔG = VX without subtracting two terms of order |z|.
            result[i] = np.linalg.solve(g.T, (self._v @ x).T).T
        return result
