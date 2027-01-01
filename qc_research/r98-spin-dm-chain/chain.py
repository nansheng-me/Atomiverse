"""CPU spin-½ XXZ representation of a chain with uniform axial DM exchange."""

from math import atan2, hypot
from operator import index

import numpy as np


def _basis(length):
    length = index(length)
    if length < 2:
        raise ValueError("A chain requires at least two sites")
    return length, np.arange(1 << length)


def hamiltonian(length, j, jz, d, ring):
    """Return the rotated Hamiltonian with the full ring twist on the last bond."""
    length, states = _basis(length)
    h = np.zeros((states.size, states.size), dtype=np.complex128)
    exchange = hypot(j, d) / 2
    parallel = float(jz) / 4
    for site in range(length if ring else length - 1):
        left = 1 << (length - 1 - site)
        right = 1 << (length - 1 - (site + 1) % length)
        down_left = (states & left) != 0
        down_right = (states & right) != 0
        h[states, states] += np.where(down_left == down_right, parallel, -parallel)

        # S+ on the left moves a down spin to the right. Fill its adjoint too.
        columns = states[down_left & ~down_right]
        rows = columns ^ (left | right)
        hop = exchange
        if site == length - 1:
            hop *= np.exp(1j * length * atan2(d, j))
        h[rows, columns] += hop
        h[columns, rows] += np.conj(hop)
    return h


def gauge(length, j, d):
    """Return the diagonal of U in site-zero-first product order."""
    length, states = _basis(length)
    weights = np.zeros(states.size)
    for site in range(1, length):
        down = (states >> (length - 1 - site)) & 1
        weights += site * (0.5 - down)
    return np.exp(1j * atan2(d, j) * weights)
