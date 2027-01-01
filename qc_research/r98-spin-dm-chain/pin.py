"""Independent Cartesian spin Hamiltonian and analytic checks, in model units."""

import json
from functools import reduce
from math import atan2, cos, hypot, sin, tau
from operator import index

import numpy as np
from pyscf.lib import PauliMatrices
from scipy.linalg import eigvalsh


def cases():
    """Yield (length, J, Jz, D, ring) for the finite-chain checks."""
    for length in (2, 4, 5):
        shifted = atan2(0.6, 0.8) + tau / length
        couplings = [(1.0, 0.0), (0.8, 0.6), (0.8, -0.6)]
        if length > 2:
            couplings.append((cos(shifted), sin(shifted)))
        for j, d in couplings:
            yield length, j, 0.7, d, False
            if length > 2:
                yield length, j, 0.7, d, True


def reference(length, j, jz, d, ring):
    """Return H, all ordered energies, and the applicable analytic residual."""
    length = index(length)
    if length < 2:
        raise ValueError("A chain requires at least two sites")
    j, jz, d = float(j), float(jz), float(d)
    dimension = 2**length
    x, y, z = PauliMatrices / 2
    terms = ((j, x, x), (j, y, y), (jz, z, z), (d, x, y), (-d, y, x))
    h = np.zeros((dimension, dimension), dtype=np.complex128)
    for site in range(length if ring else length - 1):
        for scale, left, right in terms:
            factors = [np.eye(2)] * length
            factors[site] = left
            factors[(site + 1) % length] = right
            h += scale * reduce(np.kron, factors)

    np.testing.assert_allclose(h, h.conj().T, atol=1e-13, rtol=0)
    levels = eigvalsh(h, driver="evr")
    residuals = {}
    if length == 2 and not ring:
        split = hypot(j, d) / 2
        exact = sorted([jz / 4, jz / 4, -jz / 4 - split, -jz / 4 + split])
        residuals["dimer"] = float(np.max(np.abs(levels - exact)))
    if ring:
        sites = np.arange(length)
        k = tau * sites / length
        energies = jz * (length - 4) / 4 + j * np.cos(k) + d * np.sin(k)
        waves = np.zeros((dimension, length), dtype=np.complex128)
        waves[1 << (length - 1 - sites)] = np.exp(1j * np.outer(sites, k)) / np.sqrt(length)
        residuals["plane_wave"] = float(np.max(np.abs(h @ waves - waves * energies)))
    for error in residuals.values():
        np.testing.assert_array_less(error, 1e-12)
    return h, levels, residuals


if __name__ == "__main__":
    records = []
    for args in cases():
        length, j, jz, d, ring = args
        levels, residuals = reference(*args)[1:]
        records.append(
            {
                "length": length,
                "J": j,
                "Jz": jz,
                "D": d,
                "boundary": "ring" if ring else "open",
                "energies": levels.tolist(),
                "residuals": residuals,
            }
        )
    print(json.dumps(records, allow_nan=False))
