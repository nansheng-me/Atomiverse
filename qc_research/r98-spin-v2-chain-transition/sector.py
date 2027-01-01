"""Zero-temperature longitudinal transitions of six open-chain spins on CPU."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.fft import fft
from scipy.linalg import eigh


@dataclass(frozen=True)
class Spectrum:
    """Energies in J and dimensionless weights indexed by gap row and Fourier index."""

    ground_energy: float
    q_indices: np.ndarray
    gaps: np.ndarray
    weights: np.ndarray
    m0: np.ndarray
    m1: np.ndarray


def solve() -> Spectrum:
    """Return all Szz lines and their zeroth and first moments for J = 1."""
    n = 6
    masks = [sum(1 << j for j in up) for up in combinations(range(n), n // 2)]
    rows = {mask: row for row, mask in enumerate(masks)}
    k = np.arange(n)
    spins = ((np.array(masks)[:, None] >> k) & 1) - 0.5
    bonds = spins[:, :-1] * spins[:, 1:]
    h = np.diag(bonds.sum(axis=1))
    for row, j in np.argwhere(bonds < 0):
        flipped = masks[row] ^ (3 << j)
        h[row, rows[flipped]] = 0.5

    energies, vectors = eigh(h, driver="evr")
    probes = vectors[:, :1] * fft(spins, norm="ortho")
    weights = np.abs(vectors.T @ probes) ** 2
    gaps = energies - energies[0]
    m0 = weights.sum(axis=0)
    m1 = gaps @ weights

    starts = [0]
    for i, gap in enumerate(gaps):
        if gap - gaps[starts[-1]] > 1e-10:
            starts.append(i)
    return Spectrum(energies[0].item(), k, gaps[starts], np.add.reduceat(weights, starts, axis=0), m0, m1)
