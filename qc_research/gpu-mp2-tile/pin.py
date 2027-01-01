"""Emit the all-electron H2O+ UMP2 reference on stdout, independent of tile.py."""

import json
import os
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, mp, scf

if __name__ == "__main__":
    if not Path(os.environ["TMPDIR"]).is_dir():
        raise ValueError("Set TMPDIR to an existing scratch directory")
    pyscf.lib.param.TMPDIR = os.environ["TMPDIR"]
    # python/tests/test_hf_bindings.py, water_frame, with one electron removed.
    molecule = {
        "atom": "O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692",
        "unit": "Angstrom",
        "basis": "sto-3g",
        "cart": True,
        "charge": 1,
        "spin": 1,
    }
    settings = {"conv_tol": 1e-12, "conv_tol_grad": 1e-10}
    mol = gto.M(**molecule, verbose=0)
    mf = scf.UHF(mol).run(**settings)
    if not mf.converged or (mol.nao, *mol.nelec) != (7, 5, 4):
        raise RuntimeError("Expected converged seven-orbital UHF with occupations (5, 4)")
    for c, f, e, occ, count in zip(mf.mo_coeff, mf.get_fock(), mf.mo_energy, mf.mo_occ, mol.nelec, strict=True):
        np.testing.assert_array_equal(occ, np.arange(mol.nao) < count)
        np.testing.assert_allclose(c.T @ f @ c, np.diag(e), rtol=0, atol=1e-9, equal_nan=False)
    method = mp.UMP2(mf, frozen=0)
    correlation, _ = method.kernel(with_t2=False)
    row = {
        "source": "pyscf.mp.UMP2.kernel(with_t2=False)",
        "version": pyscf.__version__,
        "molecule": molecule,
        "uhf": settings,
        "frozen": 0,
        "occupied": mol.nelec,
        "coefficients": mf.mo_coeff.tolist(),
        "energies_ha": mf.mo_energy.tolist(),
        "os_ha": float(method.e_corr_os),
        "ss_ha": float(method.e_corr_ss),
        "correlation_ha": float(correlation),
    }
    print(json.dumps(row, separators=(",", ":"), allow_nan=False))
