"""Zero-temperature longitudinal moments of the periodic eight-spin J1-J2 ring."""

from typing import NamedTuple

import numpy as np
from scipy.linalg import eigh

N = 8
CUTOFF = 1.5


class Moments(NamedTuple):
    """Energy in J1 and arrays indexed by momentum m and moment order (0, 1)."""

    ground_energy: float
    full: np.ndarray
    retained: np.ndarray
    discarded: np.ndarray


def solve() -> Moments:
    """Sum transitions in total Sz = 0, retaining energies through 1.5 J1."""
    states = [s for s in range(1 << N) if s.bit_count() == N // 2]
    row = {s: k for k, s in enumerate(states)}
    sites = np.arange(N)
    spins = ((np.array(states)[:, None] >> sites) & 1) - 0.5
    h = np.zeros((len(states), len(states)))
    for col, state in enumerate(states):
        for i in range(N):
            for distance, coupling in ((1, 1.0), (2, 0.30)):
                j = (i + distance) % N
                h[col, col] += coupling * spins[col, i] * spins[col, j]
                if spins[col, i] != spins[col, j]:
                    flipped = state ^ (1 << i) ^ (1 << j)
                    h[row[flipped], col] += coupling / 2

    energies, vectors = eigh(h)
    delta = energies - energies[0]
    phases = np.exp((-2j * np.pi / N) * np.outer(sites, sites)) / np.sqrt(N)
    probes = vectors[:, :1] * (spins @ phases)
    weights = abs(vectors.T @ probes) ** 2
    # Sum each band independently so closure tests can detect missing transitions.
    terms = np.stack((weights, delta[:, None] * weights), axis=-1)
    return Moments(
        float(energies[0]),
        terms.sum(axis=0),
        terms[delta <= CUTOFF].sum(axis=0),
        terms[delta > CUTOFF].sum(axis=0),
    )
