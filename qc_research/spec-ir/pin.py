"""Generate the water reference from independent RHF dipole differences."""

import json
import platform

import numpy as np
import pyscf
import scipy
from pyscf import gto, scf
from pyscf.hessian import thermo

# python/tests/test_hf_bindings.py, water_frame, in O, H, H order.
ATOMS = [("O", [0, 0, 0.1173]), ("H", [0, 0.7572, -0.4692]), ("H", [0, -0.7572, -0.4692])]
MASSES = np.array([15.999, 1.008, 1.008])
ORIGIN = [0.0, 0.0, 0.0]
STEPS = (2e-3, 1e-3)


def rhf(molecule):
    method = scf.RHF(molecule)
    method.conv_tol = 1e-13
    method.conv_tol_grad = 1e-10
    method.chkfile = None
    method.kernel()
    if not method.converged or not np.isfinite(method.e_tot):
        raise RuntimeError(f"Invalid RHF solution at {molecule.atom_coords()} bohr")
    return method


def main():
    molecule = gto.M(atom=ATOMS, unit="Angstrom", basis="sto-3g", charge=0, spin=0, symmetry=False, verbose=0)
    reference = rhf(molecule)
    hessian = np.asarray_chkfinite(reference.Hessian().kernel())
    analysis = thermo.harmonic_analysis(molecule, hessian, mass=MASSES)
    directions = np.asarray_chkfinite(analysis["norm_mode"])
    # Equivalent H atoms can tie for largest component. Use the first significant one.
    for mode in directions:
        mode[:] *= np.sign(mode[np.abs(mode) > 1e-7][0])
    modes = (directions * np.sqrt(MASSES)[None, :, None]).reshape(len(directions), -1).T
    geometry = molecule.atom_coords()

    def dipole(displacement):
        shifted = molecule.set_geom_(geometry + displacement, unit="Bohr", inplace=False)
        return np.asarray_chkfinite(rhf(shifted).dip_moment(unit="AU", origin=ORIGIN, verbose=0))

    def differences(vectors):
        coarse, fine = (
            np.asarray_chkfinite([(dipole(h * v) - dipole(-h * v)) / (2 * h) for v in vectors]) for h in STEPS
        )
        change = np.max(np.abs(fine - coarse))
        if change > 2e-6:
            raise ValueError(f"Step refinement failed with maximum change {change}")
        return fine, float(change)

    cartesian, delta_a = differences(np.eye(geometry.size).reshape(-1, *geometry.shape))
    direct, delta_g = differences(directions)
    if np.max(np.abs(cartesian.reshape(-1, 3, 3).sum(axis=0))) > 5e-6:
        raise ValueError("Water violates the neutral translation sum rule")

    pin = {
        "versions": {
            "python": platform.python_version(),
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "atoms_angstrom": ATOMS,
        "masses_u": MASSES.tolist(),
        "charge_e": molecule.charge,
        "spin": molecule.spin,
        "symmetry": molecule.symmetry,
        "method": "RHF",
        "basis": molecule.basis,
        "conv_tol": reference.conv_tol,
        "conv_tol_grad": reference.conv_tol_grad,
        "origin_bohr": ORIGIN,
        "dipole_unit": "AU",
        "cartesian_steps_bohr": STEPS,
        "mode_steps_bohr_sqrt_u": STEPS,
        "max_change_A_e": delta_a,
        "max_change_G_e_per_sqrt_u": delta_g,
        "A_e": cartesian.tolist(),
        "L": modes.tolist(),
        "G_e_per_sqrt_u": direct.tolist(),
    }
    print(json.dumps(pin, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
