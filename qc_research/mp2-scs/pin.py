"""Emit the independent all-electron water MP2 reference as one JSON record."""

import json

import numpy as np
import pyscf
from pyscf import gto, mp, scf

if __name__ == "__main__":
    # Geometry and unscaled checks from python/tests/test_hf_bindings.py,
    # water_frame and test_mp2_spin_scaling.
    molecule = {
        "atom": "O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692",
        "unit": "Angstrom",
        "basis": "sto-3g",
        "charge": 0,
        "spin": 0,
    }
    hf = scf.RHF(gto.M(**molecule, verbose=0)).run(conv_tol=1e-12)
    if not hf.converged:
        raise RuntimeError("Water RHF failed to converge")
    ref = mp.MP2(hf)
    ref.kernel(with_t2=False)
    np.testing.assert_equal(ref.e_corr_singles, 0.0)
    np.testing.assert_allclose(
        [ref.e_corr_os, ref.e_corr_ss],
        [-0.033515820085086, -0.002029831561832],
        atol=1e-8,
        rtol=0,
        equal_nan=False,
    )
    record = {
        "pyscf": pyscf.__version__,
        "input": molecule,
        "conv_tol": hf.conv_tol,
        "method": "RHF/RMP2, all electrons, no density fitting",
        "energies_Ha": {
            "e_hf": ref.e_hf,
            "e_corr_os": ref.e_corr_os,
            "e_corr_ss": ref.e_corr_ss,
            "e_corr_singles": ref.e_corr_singles,
            "e_corr": ref.e_corr,
            "e_tot": ref.e_tot,
            "emp2_scs": ref.emp2_scs,
            "e_tot_scs": ref.e_tot_scs,
        },
    }
    print(json.dumps(record, allow_nan=False))
