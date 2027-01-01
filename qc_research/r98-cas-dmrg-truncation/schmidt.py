"""Central Schmidt truncation of the eight-site open Heisenberg chain on CPU."""

from dataclasses import dataclass

import numpy as np

_CUT = 4
RANKS = (1, 4, 7, 1 << _CUT)


@dataclass(frozen=True)
class Truncation:
    """Full-basis state columns and per-rank observables in RANKS order."""

    ground_energy: float
    residual: float
    ground: np.ndarray
    singular_values: np.ndarray
    states: np.ndarray
    energies: np.ndarray
    discarded: np.ndarray
    leakage: np.ndarray


def sector_hamiltonian():
    """Return sorted four-up bit strings and the exchange matrix in that basis."""
    labels = np.arange(1 << (2 * _CUT))
    sector = labels[np.bitwise_count(labels) == _CUT]
    h = np.zeros((sector.size, sector.size))
    rows = np.arange(sector.size)
    # Start at the high bit. Strong bonds have an even lower bit index.
    for bit in reversed(range(2 * _CUT - 1)):
        coupling = 0.7 if bit % 2 else 1.0
        low = 1 << bit
        opposite = ((sector ^ (sector >> 1)) & low) != 0
        h[rows, rows] += np.where(opposite, -0.25, 0.25) * coupling
        flipped = sector[opposite] ^ (3 * low)
        h[rows[opposite], np.searchsorted(sector, flipped)] = coupling / 2
    return sector, h


def solve() -> Truncation:
    """Normalize each truncated state and measure its energy in strong-bond units."""
    sector, h = sector_hamiltonian()
    eigenvalues, eigenvectors = np.linalg.eigh(h)
    energy = eigenvalues[0]
    psi = eigenvectors[:, 0]
    residual = np.linalg.norm(h @ psi - energy * psi)

    ground = np.zeros(1 << (2 * _CUT))
    ground[sector] = psi
    u, s, vh = np.linalg.svd(ground.reshape(1 << _CUT, -1), full_matrices=False)
    states = np.column_stack([((u[:, :k] * s[:k]) @ vh[:k]).ravel() for k in RANKS])
    states /= np.linalg.norm(states, axis=0)
    leakage = np.sum(np.delete(states, sector, axis=0) ** 2, axis=0)
    if not np.all(leakage <= 1e-12):
        raise ValueError(f"Truncation left the four-up sector: {leakage}")

    retained = states[sector]
    energies = np.sum(retained * (h @ retained), axis=0)
    discarded = np.array([s[k:] @ s[k:] for k in RANKS])
    return Truncation(energy, residual, ground, s, states, energies, discarded, leakage)
