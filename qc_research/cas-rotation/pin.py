"""Print the independent water CASCI reference as one JSON record."""

import json

import numpy as np
import pyscf
from pyscf import ao2mo, gto, mcscf, scf


def main():
    # water_frame in python/tests/test_hf_bindings.py, coordinates in Angstrom.
    molecule = {
        "atom": "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
        "basis": "sto-3g",
        "unit": "Angstrom",
        "charge": 0,
        "spin": 0,
        "symmetry": False,
    }
    mol = gto.M(**molecule, verbose=0)
    tol = 1e-12
    mf = scf.RHF(mol).run(conv_tol=tol)
    if not mf.converged:
        raise RuntimeError("Water RHF did not converge")

    ncore, ncas, electrons = 4, 2, (1, 1)
    m = ncore + ncas
    c = mf.mo_coeff
    nmo = c.shape[1]
    if nmo != m + 1:
        raise ValueError("Expected one external orbital")
    retained = c[:, :m]
    h = retained.T @ mf.get_hcore() @ retained
    g = ao2mo.restore(1, ao2mo.full(mol, retained), m)
    overlap = mf.get_ovlp()
    cases = []
    for x, y in [(1.0, 0.0), (3 / 5, 4 / 5), (12 / 13, -5 / 13)]:
        u = np.array([[x, -y], [y, x]])
        mo = c.copy()
        mo[:, ncore:m] = c[:, ncore:m] @ u
        ci = mcscf.CASCI(mf, ncas, electrons, ncore=ncore)
        ci.canonicalization = False
        ci.fcisolver.conv_tol = tol
        total, active, _, orbitals, _ = ci.kernel(mo, ci0=None)
        if not ci.converged:
            raise RuntimeError(f"CASCI did not converge for {(x, y)}")
        np.testing.assert_array_equal(orbitals[:, :ncore], c[:, :ncore])
        np.testing.assert_array_equal(orbitals[:, m:], c[:, m:])
        np.testing.assert_allclose(orbitals.T @ overlap @ orbitals, np.eye(nmo), atol=tol, rtol=0, equal_nan=False)
        f, core = ci.get_h1eff(mo)
        np.testing.assert_allclose(total - active, core, atol=tol, rtol=0, equal_nan=False)
        eri = ao2mo.restore(1, ci.get_h2eff(mo), ncas)
        cases.append(
            {"u": u.tolist(), "f": f.tolist(), "g": eri.tolist(), "core": core, "active": active, "total": total}
        )

    record = {
        "pyscf": pyscf.__version__,
        "molecule": molecule,
        "conv_tol": tol,
        "nmo": nmo,
        "ncore": ncore,
        "ncas": ncas,
        "electrons": electrons,
        "enuc": mol.energy_nuc(),
        "h": h.tolist(),
        "g": g.tolist(),
        "cases": cases,
    }
    print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
