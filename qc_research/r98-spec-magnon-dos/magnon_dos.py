"""CPU one-magnon spectrum and per-mode DOS of a honeycomb ferromagnet."""

from operator import index

import numpy as np


def branches(n: int) -> np.ndarray:
    """Return lower and upper energies in JS units on a periodic n by n mesh."""
    n = index(n)
    if n < 1:
        raise ValueError("mesh size must be positive")
    phase = np.exp((2j * np.pi / n) * np.arange(n))
    radius = np.abs(1 + phase[:, None] + phase[None, :])
    energies = np.empty((2, n, n))
    np.subtract(3, radius, out=energies[0])
    np.add(3, radius, out=energies[1])
    return energies


def dos(energies: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin two square meshes at float64 precision or higher and return edges, counts and densities per unit x."""
    if energies.ndim != 3 or energies.shape[0] != 2 or energies.shape[1] != energies.shape[2] or not energies.size:
        raise ValueError("expected two nonempty square energy meshes")
    if (
        np.iscomplexobj(energies)
        or not np.isfinite(energies).all()
        or energies.min() < -1e-12
        or energies.max() > 6 + 1e-12
    ):
        raise ValueError("magnon energies must be real, finite and in [0, 6]")
    counts = np.empty((2, 31), dtype=np.int64)
    dtype = np.result_type(energies.dtype, np.float64)
    for i, band in enumerate(energies):
        counts[i], edges = np.histogram(band.clip(0, 6, dtype=dtype), bins=counts.shape[1], range=(0, 6))
    assert np.all(counts.sum(axis=1) == energies[0].size)
    widths = np.diff(edges)
    density = counts / (energies.size * widths)
    assert np.isfinite(density).all() and np.all(density >= 0)
    mass = density @ widths
    assert np.all(np.abs(mass - 0.5) <= 1e-12) and abs(mass.sum() - 1) <= 1e-12
    return edges, counts, density
