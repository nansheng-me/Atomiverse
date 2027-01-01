"""Two-shell collinear exchange on periodic square-lattice cells (CPU, meV)."""

from dataclasses import dataclass

import numpy as np


def design_matrix(spins):
    """Return [1, B1, B2] per cell in a batch of real ±1 spin grids."""
    spins = np.asarray(spins)
    if spins.ndim != 3 or not len(spins) or min(spins.shape[1:]) < 3:
        raise ValueError("expected a nonempty batch of grids at least 3 by 3")
    if spins.dtype.kind not in "iuf" or not np.all((spins == 1) | (spins == -1)):
        raise ValueError("spins must be real and equal to +1 or -1")
    spins = np.ascontiguousarray(spins, dtype=np.int8)
    design = np.zeros((len(spins), 3), dtype=np.float64)
    design[:, 0] = 1
    for shell, shifts in enumerate((((1, 0), (0, 1)), ((1, 1), (1, -1))), start=1):
        for shift in shifts:
            products = spins * np.roll(spins, shift, axis=(1, 2))
            design[:, shell] += products.sum(axis=(1, 2), dtype=np.int64)
    return design


@dataclass(frozen=True)
class Fit:
    """Cell coefficients (E0, J1, J2) in meV and training SSE in meV²."""

    parameters: tuple[float, float, float]
    shape: tuple[int, int]
    rank: int
    sse: float

    def predict(self, spins):
        """Predict total energies in meV for cells of the training shape."""
        spins = np.asarray(spins)
        if spins.shape[1:] != self.shape:
            raise ValueError("prediction grids must match the training shape")
        return design_matrix(spins) @ self.parameters


def fit(spins, energies):
    """Fit a full-rank batch to one finite real total energy per cell in meV."""
    spins = np.asarray(spins)
    design = design_matrix(spins)
    energies = np.asarray(energies)
    if energies.shape != (len(spins),) or energies.dtype.kind not in "iuf":
        raise ValueError("expected one real energy per cell")
    energies = energies.astype(np.float64, copy=False)
    if not np.isfinite(energies).all():
        raise ValueError("energies must be finite")
    # Common bond counts can bury the intercept below the SVD rank cutoff.
    reference = design[0, 1:].copy()
    design[:, 1:] -= reference
    coefficients, _, rank, _ = np.linalg.lstsq(design, energies, rcond=None)
    if rank < 3:
        raise ValueError(f"exchange fit requires rank 3, got rank {rank}")
    # Refine once before the large reference multiplies any coupling error.
    correction = energies - design @ coefficients.astype(np.longdouble)
    coefficients += np.linalg.lstsq(design, correction.astype(np.float64), rcond=None)[0]
    residuals = design @ coefficients - energies
    coefficients[0] -= reference @ coefficients[1:]
    return Fit(
        tuple(map(float, coefficients)),
        spins.shape[1:],
        int(rank),
        float(residuals @ residuals),
    )
