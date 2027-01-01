"""Lowest magnetization levels of an open spin-1/2 ladder, in rung units."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh


@dataclass(frozen=True)
class Level:
    """Energy and global leg parity with unit-vector residual norms."""

    energy: float
    parity: float
    residual: float
    parity_residual: float


def _exchange(states, bonds):
    """Sum unit-strength Heisenberg bonds in a sorted fixed-population basis."""
    diagonal = np.zeros(states.size)
    indices = np.arange(states.size)
    rows, columns, values = [indices], [indices], [diagonal]
    for i, j in bonds:
        opposite = np.flatnonzero(((states >> i) ^ (states >> j)) & 1)
        diagonal += 0.25
        diagonal[opposite] -= 0.5
        partner = states[opposite] ^ ((1 << i) | (1 << j))
        rows.append(opposite)
        columns.append(np.searchsorted(states, partner))
        values.append(np.full(opposite.size, 0.5))

    matrix = coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
        shape=(states.size, states.size),
    ).tocsr()
    matrix.eliminate_zeros()
    return matrix


class Sector:
    """Reuse the basis, leg swap and bond sums for a fixed total Sz."""

    def __init__(self, rungs, magnetization):
        if rungs < 1 or magnetization not in (0, 1):
            raise ValueError("Require at least one rung and magnetization 0 or 1")
        sites = range(2 * rungs)
        up = combinations(sites, rungs + magnetization)
        states = np.array(sorted(sum(1 << i for i in group) for group in up))
        even = sum(1 << i for i in sites[::2])
        swapped = ((states & even) << 1) | ((states >> 1) & even)
        self._swap = np.searchsorted(states, swapped)
        self._swap.setflags(write=False)
        self._rung = _exchange(states, ((i, i + 1) for i in sites[::2]))
        self._leg = _exchange(states, ((i, i + 2) for i in sites[:-2]))

    @property
    def swap(self):
        """Indices for exchanging the two legs simultaneously on all rungs."""
        return self._swap

    def hamiltonian(self, coupling):
        """Return H for the specified ratio of leg to rung exchange."""
        return self._rung + coupling * self._leg

    def lowest(self, coupling):
        """Return the lowest level and check the action of H and the leg swap."""
        h = self.hamiltonian(coupling)
        if h.shape[0] == 1:
            energy, vector = h[0, 0], np.ones(1)
        else:
            start = np.random.default_rng(98).standard_normal(h.shape[0])
            energies, vectors = eigsh(h, k=1, which="SA", tol=1e-12, v0=start)
            energy, vector = energies[0], vectors[:, 0]
        vector /= np.linalg.norm(vector)
        swapped = vector[self.swap]
        parity = vector @ swapped
        return Level(
            float(energy),
            float(parity),
            float(np.linalg.norm(h @ vector - energy * vector)),
            float(np.linalg.norm(swapped - np.sign(parity) * vector)),
        )


@dataclass(frozen=True)
class Spectrum:
    """Sector minima and their energy difference in units of rung exchange."""

    ground: Level
    triplet: Level

    @property
    def gap(self):
        return self.triplet.energy - self.ground.energy


class Ladder:
    """Open two-leg ladder with antiferromagnetic rung exchange set to one."""

    def __init__(self, rungs):
        self._zero = Sector(rungs, 0)
        self._one = Sector(rungs, 1)

    def solve(self, coupling):
        """Compute the M=0 and M=1 minima at one leg coupling."""
        return Spectrum(self._zero.lowest(coupling), self._one.lowest(coupling))
