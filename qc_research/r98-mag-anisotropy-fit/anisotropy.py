"""CPU least-squares fit of a symmetric, traceless anisotropy tensor."""

from typing import NamedTuple

import numpy as np


class AnisotropyFit(NamedTuple):
    """Energies in meV, with an orthonormal column basis for the minimum space."""

    offset: float
    tensor: np.ndarray
    spectrum: np.ndarray
    minimum_space: np.ndarray
    rank: int
    singular_values: np.ndarray

    @property
    def minimum_energy(self) -> float:
        """Minimum directional energy in meV, including the isotropic offset."""
        return float(self.offset + self.spectrum[0])


def fit(directions, energies) -> AnisotropyFit:
    """Fit E(n) = c + n.T @ K @ n from (N, 3) unit vectors and (N,) meV values.

    Raise ValueError for invalid float64 data or unidentifiable parameters.
    A common energy shift changes only the offset and minimum energy.
    Eigenvalues within 1e-12 meV of the lowest define the minimum space.
    """
    directions = np.asarray(directions)
    energies = np.asarray(energies)
    if directions.ndim != 2 or directions.shape[1] != 3:
        raise ValueError("Expected directions of shape (N, 3)")
    count = len(directions)
    if energies.shape != (count,):
        raise ValueError("Expected one energy per direction, shape (N,)")
    if directions.dtype != np.float64 or energies.dtype != np.float64:
        raise ValueError("Expected float64 directions and energies")
    if not np.isfinite(directions).all() or not np.isfinite(energies).all():
        raise ValueError("Directions and energies must be finite")
    if count < 6:
        raise ValueError("Unidentifiable fit: at least six directions required")
    if not np.allclose(np.linalg.vector_norm(directions, axis=1), 1, atol=1e-12, rtol=0):
        raise ValueError("Expected unit directions within 1e-12")

    x, y, z = directions.T
    design = np.empty((count, 6), order="F")
    design[:, 0] = 1
    zz = z * z
    design[:, 1] = x * x - zz
    design[:, 2] = y * y - zz
    design[:, 3] = 2 * x * y
    design[:, 4] = 2 * x * z
    design[:, 5] = 2 * y * z

    # Keep roundoff from a large common offset out of the eigenvalue gaps.
    reference = energies[0]
    coefficients, _, rank, singular_values = np.linalg.lstsq(design, energies - reference, rcond=1e-12)
    if rank < 6:
        raise ValueError(f"Unidentifiable fit: design rank {rank}, need 6")

    offset, xx, yy, xy, xz, yz = coefficients
    offset += reference
    tensor = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, -xx - yy]])
    spectrum, axes = np.linalg.eigh(tensor)
    minimum_space = axes[:, spectrum - spectrum[0] <= 1e-12]
    return AnisotropyFit(float(offset), tensor, spectrum, minimum_space, int(rank), singular_values)
