"""Offline empirical Si inputs and independent dense PySCF bond projection."""

import json
from itertools import product

import numpy as np
import pyscf
import scipy
from pyscf import gto
from pyscf.gto.ft_ao import ft_ao
from pyscf.lo.orth import vec_lowdin
from scipy.linalg import eigh, eigvalsh

BOHR_ANG = 0.529177210903
A_ANG = 5.43
A = A_ANG / BOHR_ANG
CUTOFF_RY = 6.0
# Cohen and Bergstresser, Phys. Rev. 141, 789 (1966), symmetric Si form factors.
FORM_RY = {3: -0.21, 8: 0.04, 11: 0.08}
FCC = (1 - np.eye(3)) * (A / 2)
TAU = np.full(3, A / 4)


def silicon():
    """Yield fractional k, Cartesian k+G (inverse bohr) and occupied Bloch columns."""
    reciprocal = np.rint(A * np.linalg.inv(FCC).T).astype(int)
    # |(k+G)·a_i|/(2π) bounds each primitive coefficient, including the half shift.
    bound = int(np.ceil(np.sqrt(CUTOFF_RY) * np.linalg.norm(FCC[0]) / (2 * np.pi) + 0.5))
    vectors = np.array(list(product(range(-bound, bound + 1), repeat=3))) @ reciprocal
    scale = 2 * np.pi / A
    for k in product((0.0, 0.5), repeat=3):
        shifted = (vectors + k @ reciprocal) * scale
        kinetic = np.sum(shifted**2, axis=1)
        keep = kinetic <= CUTOFF_RY
        g = vectors[keep]
        delta = g[:, None, :] - g[None, :, :]
        shell = np.sum(delta**2, axis=2)
        potential = sum(v * (shell == n) for n, v in FORM_RY.items())
        h = np.diag(kinetic[keep]) + potential * (1 + np.exp(-1j * scale * (delta @ TAU))) / 2
        energy, states = eigh(h, subset_by_index=(0, 4))
        if energy[4] - energy[3] <= 1e-8:
            raise ArithmeticError(f"unresolved occupied subspace at {k}")
        yield k, shifted[keep], states[:, :4].copy()


def bond_basis():
    """Place one s Gaussian halfway to each nearest periodic Si neighbor."""
    sites = TAU + np.array(list(product((-1, 0, 1), repeat=3))) @ FCC
    radius = np.linalg.norm(sites, axis=1)
    nearest = sites[np.isclose(radius, radius.min(), rtol=0, atol=1e-12)]
    if len(nearest) != 4:
        raise ArithmeticError("expected four nearest neighbors")
    atoms = [("H", center) for center in sorted((nearest / 2).tolist(), reverse=True)]
    return gto.M(atom=atoms, unit="Bohr", basis={"H": [[0, [BOHR_ANG**2, 1.0]]]}, verbose=0)


def reference(basis, q, occupied):
    """Return the spectrum, bond metric, orthonormal orbitals and gauge via Löwdin."""
    trials = ft_ao(basis, q)
    trials /= np.linalg.norm(trials, axis=0)
    projected = (occupied @ occupied.conj().T) @ trials
    metric = projected.conj().T @ projected
    eigenvalues = eigvalsh(metric)
    if eigenvalues[0] <= 0.01**2:
        raise ArithmeticError("insufficient overlap before Löwdin orthogonalization")
    orbitals = vec_lowdin(projected)
    return np.sqrt(eigenvalues[::-1]), metric, orbitals, occupied.conj().T @ orbitals


if __name__ == "__main__":
    basis = bond_basis()
    rows = []
    for k, q, occupied in silicon():
        spectrum, metric, _, _ = reference(basis, q, occupied)
        rows.append(
            {
                "k": k,
                "g": len(q),
                "s": spectrum.tolist(),
                "B": np.stack((metric.real, metric.imag), axis=-1).tolist(),
            }
        )
    settings = {
        "model": "diamond Si empirical pseudopotential",
        "a_ang": A_ANG,
        "bohr_ang": BOHR_ANG,
        "cutoff_ry": CUTOFF_RY,
        "form_ry": FORM_RY,
        "mesh": [2, 2, 2],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pyscf": pyscf.__version__,
        "s_min": min(row["s"][-1] for row in rows),
    }
    print(json.dumps(settings, allow_nan=False))
    for row in rows:
        print(json.dumps(row, allow_nan=False))
