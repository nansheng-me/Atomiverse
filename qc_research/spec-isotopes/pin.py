"""Generate an independent fixed-geometry water isotope reference on stdout."""

import json
import sys

import numpy as np
import pyscf
import scipy
from pyscf import gto, scf
from pyscf.data import nist
from pyscf.hessian import thermo

# python/tests/test_hf_bindings.py::water_frame, in atom order O, H, H.
XYZ = [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]]
MASSES = {"H": [15.994915, 1.007825, 1.007825], "D": [15.994915, 2.014102, 2.014102]}
LABELS = ("antisymmetric stretch", "symmetric stretch", "bend")
STEP = 1e-5  # bohr


def internal_coordinates(xyz):
    """Return both bond lengths in bohr and the included angle in radians."""
    a, b = xyz[1:] - xyz[0]
    r, s = np.linalg.norm(a), np.linalg.norm(b)
    return np.array([r, s, np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)])


def labeled_modes(mol, hessian, masses):
    """Identify each mode independently by the largest internal displacement."""
    analysis = thermo.harmonic_analysis(mol, hessian, mass=np.array(masses))
    values = analysis["force_const_au"]
    if values.shape != (3,) or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("Expected three real, positive vibrational eigenvalues")
    xyz = mol.atom_coords()
    radius = internal_coordinates(xyz)[0]
    modes = {}
    for nu, mode in zip(analysis["freq_wavenumber"], analysis["norm_mode"], strict=True):
        dx = STEP * mode / np.linalg.norm(mode)
        dr, ds, angle = (internal_coordinates(xyz + dx) - internal_coordinates(xyz - dx)) / (2 * STEP)
        sizes = np.abs([(dr - ds) / np.sqrt(2), (dr + ds) / np.sqrt(2), radius * angle])
        label = LABELS[np.argmax(sizes)]
        if np.count_nonzero(np.isclose(sizes, sizes.max())) != 1 or label in modes:
            raise ValueError("Ambiguous water vibration")
        modes[label] = {"frequency_cm": float(nu), "mode": mode.tolist()}
    if modes.keys() != set(LABELS):
        raise ValueError("Missing water vibration")
    return modes


def main():
    """Compute one analytic electronic plus nuclear Hessian and two spectra."""
    mol = gto.M(atom=list(zip("OHH", XYZ, strict=True)), unit="Angstrom", basis="sto-3g", charge=0, spin=0, verbose=0)
    hf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_cpscf=1e-10)
    if not hf.converged:
        raise RuntimeError("RHF did not converge")
    hessian = hf.Hessian().kernel()
    spectra = {key: labeled_modes(mol, hessian, masses) for key, masses in MASSES.items()}
    pairs = {}
    for label in LABELS:
        h, d = spectra["H"][label], spectra["D"][label]
        pairs[label] = {
            "H": h,
            "D": d,
            "shift_cm": h["frequency_cm"] - d["frequency_cm"],
            "ratio": d["frequency_cm"] / h["frequency_cm"],
        }
    reference = {
        "versions": {
            "python": sys.version.split()[0],
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "settings": {
            "method": "RHF",
            "basis": mol.basis,
            "spin": mol.spin,
            "charge": mol.charge,
            "conv_tol": hf.conv_tol,
            "conv_tol_cpscf": hf.conv_tol_cpscf,
            "step_bohr": STEP,
            "exclude_trans": True,
            "exclude_rot": True,
        },
        "atoms": ["O", "H", "H"],
        "xyz_angstrom": XYZ,
        "masses_u": MASSES,
        "constants": {
            "hartree_J": nist.HARTREE2J,
            "u_kg": nist.ATOMIC_MASS,
            "bohr_m": nist.BOHR_SI,
            "c_m_s": nist.LIGHT_SPEED_SI,
        },
        "units": {"frequency_cm": "cm^-1", "shift_cm": "cm^-1", "mode": "u^-1/2", "ratio": "dimensionless"},
        "hessian_Eh_bohr2": hessian.transpose(0, 2, 1, 3).reshape(9, 9).tolist(),
        "pairs": pairs,
    }
    print(json.dumps(reference, allow_nan=False))


if __name__ == "__main__":
    main()
