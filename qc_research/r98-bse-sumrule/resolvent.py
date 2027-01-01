"""CPU dipole response of a real symmetric singlet Hamiltonian."""

import numpy as np


class Resolvent:
    """Solve for all Cartesian dipoles at one complex energy in Hartree."""

    def __init__(self, h, dipoles):
        """Take H in Hartree and spin-adapted transition dipoles in bohr."""
        self._minus_h = np.negative(h, dtype=complex)
        self._probes = np.stack((dipoles, (2 / 3) * (h @ dipoles)))

    def __call__(self, z):
        """Return complex dipole and oscillator-strength responses, in that order."""
        shifted = self._minus_h.copy()
        np.fill_diagonal(shifted, shifted.diagonal() + z)
        x = np.linalg.solve(shifted, self._probes[0])
        return np.einsum("sij,ij->s", self._probes, x)


def moments(response, radius, nodes):
    """Extract M0 through M4 on an origin-centered circle enclosing every pole."""
    z = radius * np.exp(2j * np.pi * np.arange(nodes) / nodes)
    g = np.array([response(shift)[0] for shift in z])
    return (z ** np.arange(1, 6)[:, None]) @ g / nodes
