"""Real CAS(2,3) ground state and natural orbitals of a Hubbard triangle."""

from typing import NamedTuple

import numpy as np


class Solution(NamedTuple):
    """Two lowest energies and ground-state data in the supplied orbital basis."""

    energies: np.ndarray
    ci: np.ndarray
    density: np.ndarray
    occupations: np.ndarray
    orbitals: np.ndarray

    def blocks(self) -> list[tuple[int, np.ndarray]]:
        """Return multiplicity and projector for each descending occupation block."""
        blocks = []
        start = 0
        for end in range(1, len(self.occupations) + 1):
            if end < len(self.occupations) and abs(self.occupations[end] - self.occupations[start]) <= 1e-10:
                continue
            vectors = self.orbitals[:, start:end]
            blocks.append((end - start, vectors @ vectors.T))
            start = end
        return blocks


def solve(delta: float, basis: np.ndarray) -> Solution:
    """Solve at site-0 offset delta in hopping units, with basis columns in site coordinates.

    Raise ValueError unless the basis is finite, real, 3 × 3 and orthogonal to 1e-12.
    """
    q = np.asarray(basis)
    if q.shape != (3, 3) or q.dtype.kind not in "iuf" or not np.isfinite(q).all():
        raise ValueError("basis must be a finite real 3 × 3 matrix")
    q = np.ascontiguousarray(q, dtype=np.float64)
    identity = np.eye(3)
    if not np.allclose(q.T @ q, identity, atol=1e-12, rtol=0):
        raise ValueError("basis columns must be orthonormal")

    h = identity - np.ones((3, 3))
    h[0, 0] = delta
    h = q.T @ h @ q

    # Row i contains the amplitudes of the doubly occupied site i in
    # the orbital product basis, with beta varying fastest.
    pairs = (q[:, :, None] * q[:, None, :]).reshape(3, 9)
    ham = np.kron(h, identity) + np.kron(identity, h) + 5 * (pairs.T @ pairs)
    energies, states = np.linalg.eigh(ham)
    ci = np.ascontiguousarray(states[:, 0]).reshape(3, 3)
    density = ci @ ci.T + ci.T @ ci
    negative, orbitals = np.linalg.eigh(-density)
    return Solution(energies[:2], ci, density, -negative, orbitals)
