#!/usr/bin/env python3
"""Print independent PySCF TDA spectra for the frozen silicon windows in Hartree."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf.gw.bse import bse_full_diagonalization


def spectra(eps, eri, nocc):
    """Factor the real chemist ERIs once for both restricted spin sectors."""
    n = len(eps)
    coulomb = np.asarray_chkfinite(eri.reshape(n * n, n * n))
    values, vectors = np.linalg.eigh(coulomb)
    if values[0] < -1e-13:
        raise ValueError(f"Indefinite Coulomb matrix, minimum eigenvalue {values[0]} Ha")
    factors = np.sqrt(values.clip(min=0))[:, None] * vectors.T
    np.testing.assert_allclose(factors.T @ factors, coulomb, rtol=0, atol=1e-13, equal_nan=False)
    lpq = factors.reshape(1, n * n, n, n)
    return {
        spin: bse_full_diagonalization(spin[0], [nocc], eps[None, :], lpq, TDA=True)[0].tolist()
        for spin in ("singlet", "triplet")
    }


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "fixtures" / "si.npz"
    with np.load(path, allow_pickle=False) as data:
        energies, integrals, occupied = data["eps"], data["eri"], int(data["nocc"])
    windows = []
    for start, stop in ((0, 12), (0, 8), (1, 8), (1, 7)):
        bands = slice(start, stop)
        roots = spectra(energies[bands], integrals[(bands,) * 4], occupied - start)
        windows.append(
            {
                "occupied": list(range(start, occupied)),
                "empty": list(range(occupied, stop)),
                "transitions": (occupied - start) * (stop - occupied),
                "roots_Ha": roots,
            }
        )
    print(
        json.dumps(
            {
                "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "pyscf": pyscf.__version__,
                "windows": windows,
            },
            allow_nan=False,
        )
    )
