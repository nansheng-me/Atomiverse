"""Extract ordered water pair energies solely from frozen-space RMP2 totals."""

import json
from itertools import combinations

import numpy as np
import pyscf
from pyscf import gto, mp, scf


def water_pin():
    molecule = {
        "atom": "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
        "unit": "Angstrom",
        "basis": "sto-3g",
        "charge": 0,
        "spin": 0,
    }
    hf = scf.RHF(gto.M(**molecule, verbose=0)).run(conv_tol=1e-12)
    if not hf.converged or not np.isrealobj(hf.mo_coeff):
        raise ValueError("Expected converged real water RHF orbitals")
    full = mp.MP2(hf)
    nocc = int(full.nocc)
    nvir = full.nmo - nocc
    if (nocc, nvir) != (5, 2):
        raise ValueError("Expected five occupied and two virtual orbitals")
    eris = full.ao2mo()
    full.kernel(eris=eris, with_t2=False)
    totals = [full.e_corr_os, full.e_corr_ss]
    np.testing.assert_allclose(totals, [-0.033515820085086, -0.002029831561832], atol=1e-8, rtol=0, equal_nan=False)

    occupied = set(range(nocc))

    def channels(*active):
        subset = mp.MP2(hf, frozen=sorted(occupied.difference(active)))
        subset.kernel(with_t2=False)
        return np.array([subset.e_corr_os, subset.e_corr_ss])

    pairs = np.empty((2, nocc, nocc))
    for i in range(nocc):
        pairs[:, i, i] = channels(i)
    for i, j in combinations(range(nocc), 2):
        cross = channels(i, j) - pairs[:, i, i] - pairs[:, j, j]
        pairs[:, i, j] = pairs[:, j, i] = cross / 2
    np.testing.assert_allclose(pairs.sum(axis=(1, 2)), totals, atol=1e-12, rtol=0, equal_nan=False)

    return {
        "pyscf": pyscf.__version__,
        "molecule": molecule,
        "reference": "RHF",
        "conv_tol": hf.conv_tol,
        "nocc": nocc,
        "eps_Ha": eris.mo_energy.tolist(),
        "ovov_Ha": np.asarray(eris.ovov).reshape(nocc, nvir, nocc, nvir).tolist(),
        "pairs_os_ss_Ha": pairs.tolist(),
        "os_ss_Ha": totals,
        "corr_Ha": full.e_corr,
    }


if __name__ == "__main__":
    print(json.dumps(water_pin(), allow_nan=False, separators=(",", ":")))
