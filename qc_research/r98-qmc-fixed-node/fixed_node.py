"""Deterministic imaginary-time projection in one oscillator pocket."""

from typing import NamedTuple

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded


class Projection(NamedTuple):
    """Grid and Euclidean unit vector including both walls, in oscillator units."""

    x: np.ndarray
    psi: np.ndarray
    initial_energy: float
    energy: float
    residual: float


def project(
    wall: float,
    *,
    length: float = 8.0,
    h: float = 1 / 128,
    dt: float = 0.1,
    steps: int = 120,
) -> Projection:
    """Project on (wall, wall + length) with steps of imaginary time dt."""
    if not (np.isfinite(wall) and 0 < h <= length < np.inf and 0 < dt < np.inf and steps > 0):
        raise ValueError("Require a finite wall, positive grid and positive projection time")
    intervals = round(length / h)
    if intervals < 2 or not np.isclose(intervals * h, length, rtol=1e-14, atol=0):
        raise ValueError("The pocket must contain at least two whole grid intervals")

    y = np.arange(intervals + 1) * h
    x = wall + y
    diagonal = 1 / h**2 + x[1:-1] ** 2 / 2
    neighbor = -0.5 / h**2

    def apply_h(u):
        hu = diagonal * u
        hu[:-1] += neighbor * u[1:]
        hu[1:] += neighbor * u[:-1]
        return hu

    # Store the lower triangle of I + dt H. The final subdiagonal slot is unused.
    bands = np.zeros((2, intervals - 1), order="F")
    bands[0] = 1 + dt * diagonal
    bands[1, :-1] = dt * neighbor
    factor = cholesky_banded(bands, lower=True, overwrite_ab=True)

    # Remove the common exp(-h²) factor to keep the first sample nonzero.
    u = y[1:-1] * np.exp(h**2 - y[1:-1] ** 2)
    u /= np.linalg.norm(u)
    initial_energy = float(u @ apply_h(u))
    for _ in range(steps):
        u = cho_solve_banded((factor, True), u, overwrite_b=True, check_finite=False)
        u /= np.linalg.norm(u)

    hu = apply_h(u)
    energy = float(u @ hu)
    residual = float(np.linalg.norm(hu - energy * u))
    return Projection(x, np.pad(u, 1), initial_energy, energy, residual)
