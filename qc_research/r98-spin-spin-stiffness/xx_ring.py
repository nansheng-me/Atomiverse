"""CPU exact diagonalization of a spin-1/2 XX ring at zero field, J = 1."""

from cmath import exp
from itertools import combinations
from math import inf, isfinite

import numpy as np
from scipy.linalg import eigvalsh, ishermitian


def _sector(length, n):
    """Build the open chain and index the exchange from site 0 to site L-1."""
    basis = (sum(1 << j for j in sites) for sites in combinations(range(length), n))
    index = {mask: row for row, mask in enumerate(basis)}
    block = np.zeros((len(index), len(index)), dtype=complex, order="F")
    rows, cols = [], []
    last = 1 << (length - 1)
    for mask, col in index.items():
        for j in range(length - 1):
            if ((mask >> j) & 3) in (1, 2):
                block[index[mask ^ (3 << j)], col] = 0.5
        if mask & 1 and not mask & last:
            rows.append(index[mask ^ (1 | last)])
            cols.append(col)
    return block, rows, cols


def ground_states(length, twists):
    """Map each total twist in radians to (minimum total energy, up-spin count)."""
    if length < 4 or length % 2:
        raise ValueError("Require even length >= 4")
    best = dict.fromkeys(twists, (inf, 0))
    if not best or not all(map(isfinite, best)):
        raise ValueError("Supply at least one finite twist")
    for n in range(length + 1):
        block, rows, cols = _sector(length, n)
        for phi in best:
            # S+ on the last site and S- on site 0. Spins carry no fermion sign.
            hop = 0.5 * exp(1j * phi)
            block[rows, cols] = hop
            block[cols, rows] = hop.conjugate()
            if not ishermitian(block):
                raise ArithmeticError(f"Non-Hermitian block for {length=}, {n=}, {phi=}")
            energy = eigvalsh(block, subset_by_index=(0, 0))[0]
            best[phi] = min(best[phi], (float(energy), n))
        del block
    return best


def stiffness(length, states, h):
    """Estimate L E''(0) from ground states at 0 and ±h radians.

    For small rings, try the tested sequence h = 0.20, 0.10, 0.05 radians.
    The factor L/h² amplifies energy roundoff. At very small h, all three
    energies can round to the same value and give a spurious zero stiffness.
    """
    if not isfinite(h) or h <= 0:
        raise ValueError("Use a finite positive step in radians")
    zero = states[0][0]
    return length * ((states[h][0] - zero) + (states[-h][0] - zero)) / h**2
