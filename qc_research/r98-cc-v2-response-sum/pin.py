#!/usr/bin/env python3
"""Independent site-basis full-CI field curvatures for the Hubbard dimer."""

import json

import numpy as np
import pyscf
from pyscf.fci import direct_spin1


def field_scan(t, u, b):
    """Return field energies (eV) and five-point estimates of -E''(0) (1/eV)."""
    eri = np.zeros((2, 2, 2, 2))
    eri[0, 0, 0, 0] = eri[1, 1, 1, 1] = u
    fields = (-0.020, -0.010, -0.005, 0.0, 0.005, 0.010, 0.020)
    matrices = np.empty((len(fields), 4, 4))
    for index, field in enumerate(fields):
        h1 = np.array([[b - field, -t], [-t, field - b]], dtype=np.float64)
        addresses, matrix = direct_spin1.pspace(h1, eri, 2, (1, 1), np=4)
        if sorted(addresses) != [0, 1, 2, 3] or not np.array_equal(matrix, matrix.T):
            raise ValueError("Expected a complete symmetric four-determinant Hamiltonian")
        matrices[index] = matrix

    energy = dict(zip(fields, np.linalg.eigvalsh(matrices)[:, 0], strict=True))
    chi = {
        h: (energy[-2 * h] - 16 * energy[-h] + 30 * energy[0] - 16 * energy[h] + energy[2 * h]) / (12 * h**2)
        for h in (0.005, 0.010)
    }
    return energy, chi


if __name__ == "__main__":
    for u, b in ((0, 0), (4, 0), (4, 0.6)):
        energy, chi = field_scan(1, u, b)
        print(
            json.dumps(
                {
                    "pyscf": pyscf.__version__,
                    "numpy": np.__version__,
                    "t_eV": 1,
                    "U_eV": u,
                    "b_eV": b,
                    "energy_eV_by_field_eV": energy,
                    "chi_per_eV_by_step_eV": chi,
                },
                allow_nan=False,
            )
        )
