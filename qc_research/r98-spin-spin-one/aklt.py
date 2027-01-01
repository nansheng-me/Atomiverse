"""Exact CPU spectra of the spin-1 AKLT chain, with one unit per bond projector."""

import operator
from itertools import pairwise

import numpy as np


def bond_projector():
    """Select total spin two in the two-site (1, 0, -1) product basis."""
    z = np.diag([1, 0, -1])
    plus = np.diag([np.sqrt(2.0)] * 2, 1)
    exchange = np.kron(z, z) + (np.kron(plus, plus.T) + np.kron(plus.T, plus)) / 2
    return (exchange @ exchange + 3 * exchange + 2 * np.eye(9)) / 6


def spectra(n):
    """Return boundary -> total magnetization -> sorted energies for n >= 3."""
    n = operator.index(n)
    if n < 3:
        raise ValueError("A ring needs at least three distinct sites")
    projector = bond_projector()
    transitions = [np.flatnonzero(column) for column in projector.T]
    additions = {"open": tuple(pairwise(range(n))), "periodic": ((n - 1, 0),)}
    strides = 3 ** np.arange(n)
    states = np.arange(3**n)
    digits = states[:, None] // strides % 3
    magnetization = n - digits.sum(axis=1)
    # Every local transition preserves M, so only current-sector indices are read.
    index = np.empty_like(states)
    result = {boundary: {} for boundary in additions}
    for m in range(-n, n + 1):
        basis = states[magnetization == m]
        index[basis] = np.arange(basis.size)
        block = np.zeros((basis.size, basis.size))
        for boundary, bonds in additions.items():
            for i, j in bonds:
                pairs = 3 * digits[basis, i] + digits[basis, j]
                for source, targets in enumerate(transitions):
                    columns = np.flatnonzero(pairs == source)
                    if not columns.size:
                        continue
                    delta = (targets // 3 - source // 3) * strides[i] + (targets % 3 - source % 3) * strides[j]
                    rows = index[basis[columns] + delta[:, None]]
                    block[rows, columns] += projector[targets, source, None]
            if not np.array_equal(block, block.T):
                raise ValueError(f"Asymmetric Hamiltonian in sector M={m}")
            result[boundary][m] = np.linalg.eigvalsh(block)
    return result
