"""Emit independent PySCF total gradients and displaced correlation energies as JSON Lines."""

import json
import sys
from contextlib import redirect_stdout
from itertools import product

import numpy as np

# PySCF captures its default diagnostic stream at import time.
with redirect_stdout(sys.stderr):
    import pyscf
    from pyscf import gto, mp, scf

SCF = {"conv_tol": 1e-13, "conv_tol_grad": 1e-10}
STEPS = {"h": 0.002, "h/2": 0.001}


def reference(mol, *, with_t2):
    """Run a fresh all-electron RHF and canonical MP2 at one geometry."""
    hf = scf.RHF(mol).run(**SCF)
    if not hf.converged or not np.isfinite(hf.e_tot):
        raise RuntimeError(f"Invalid RHF solution at {mol.atom_coords()}")
    pt = mp.MP2(hf)
    pt.kernel(with_t2=with_t2)
    if not np.isfinite(pt.e_corr):
        raise ArithmeticError("Nonfinite MP2 energy")
    return hf, pt


def analytic(mol):
    """Return RHF and MP2 total derivatives on the same reference in Ha/Bohr."""
    hf, pt = reference(mol, with_t2=True)
    return hf.nuc_grad_method().kernel(), pt.nuc_grad_method().kernel()


def pin(case, mol):
    coords = mol.atom_coords()
    rhf, total = analytic(mol)
    energies = []
    for atom, axis, step, sign in product(range(mol.natm), range(3), STEPS, (-1, 1)):
        displaced = coords.copy()
        displaced[atom, axis] += sign * STEPS[step]
        _, pt = reference(mol.set_geom_(displaced, unit="Bohr", inplace=False), with_t2=False)
        energies.append({"atom": atom, "axis": axis, "step": step, "sign": sign, "e_corr": float(pt.e_corr)})
    return {
        "case": case,
        "pyscf": pyscf.__version__,
        "atoms": [mol.atom_symbol(i) for i in range(mol.natm)],
        "coords": coords.tolist(),
        "units": {"coords": "Bohr", "steps": "Bohr", "e_corr": "Ha", "gradient": "Ha/Bohr"},
        "settings": {
            "basis": mol.basis,
            "cart": mol.cart,
            "charge": mol.charge,
            "spin": mol.spin,
            "symmetry": mol.symmetry,
            "method": "RHF/RMP2",
            "frozen": 0,
            "density_fitting": False,
            "spin_scaling": False,
            "precision": "float64",
            **SCF,
        },
        "steps": STEPS,
        "rhf_gradient": rhf.tolist(),
        "mp2_gradient": total.tolist(),
        "correlation_gradient": (total - rhf).tolist(),
        "energies": energies,
    }


if __name__ == "__main__":
    water = gto.M(
        atom="O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692",
        basis="sto-3g",
        unit="Angstrom",
        cart=True,
        symmetry=False,
        verbose=0,
    )
    shifted = water.atom_coords()
    shifted[1] += (0.10, 0.04, -0.03)
    distorted = water.set_geom_(shifted, unit="Bohr", inplace=False)
    for name, system in (("water", water), ("distorted", distorted)):
        with redirect_stdout(sys.stderr):
            record = pin(name, system)
        print(json.dumps(record, allow_nan=False, separators=(",", ":")))
