"""Two-step Cartesian derivatives of closed-shell MP2 correlation energies."""

from itertools import combinations
from math import fsum
from typing import NamedTuple

import numpy as np
from pyscf import scf


def _pair_energy(ovov, occupied, virtual):
    """Sum unique spin pairs from real (ia|jb) integrals and orbital energies in Ha."""
    gaps = occupied[:, None] - virtual
    if not gaps.size or not np.isfinite(gaps).all() or np.any(gaps >= 0):
        raise ValueError("MP2 requires occupied and virtual orbitals with a positive excitation gap")

    # Order opposite-spin pairs alpha first. Both spatial indices then run freely.
    a, b = np.triu_indices(virtual.size, k=1)
    terms = []
    for i, block in enumerate(ovov):
        denominator = gaps[i, :, None, None] + gaps
        terms.append(np.sum(block**2 / denominator))
    # Equal spins require strict spatial order on both pairs. Alpha and beta contribute equally.
    for i, j in combinations(range(occupied.size), 2):
        antisymmetric = ovov[i, a, j, b] - ovov[i, b, j, a]
        terms.append(2 * np.sum(antisymmetric**2 / (gaps[i, a] + gaps[j, b])))
    energy = fsum(terms)
    if not np.isfinite(energy):
        raise ArithmeticError("Nonfinite MP2 correlation energy")
    return energy


def correlation_energy(mol):
    """Return the all-electron dense MP2 correlation energy (Ha) after a fresh RHF solve."""
    if mol.spin or mol.nelectron % 2 or mol.has_ecp():
        raise ValueError("Expected a closed-shell all-electron molecule")
    hf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
    if not hf.converged or not np.isfinite(hf.e_tot):
        raise RuntimeError(f"Invalid RHF solution at {mol.atom_coords()}")
    nocc = mol.nelectron // 2
    co, cv = np.split(hf.mo_coeff, [nocc], axis=1)
    if not co.size or not cv.size or np.iscomplexobj(hf.mo_coeff):
        raise ValueError("Expected real occupied and virtual orbitals")

    # Swap indices within both AO pairs when virtual space is smaller.
    swap = cv.shape[1] < nocc
    first, second = (cv, co) if swap else (co, cv)
    eri = mol.intor("int2e", aosym="s1")
    eri = np.einsum("pqrs,pi->iqrs", eri, first, optimize=True)
    eri = np.einsum("iqrs,rj->iqjs", eri, first, optimize=True)
    eri = np.einsum("iqjs,qa->iajs", eri, second, optimize=True)
    eri = np.einsum("iajs,sb->iajb", eri, second, optimize=True)
    ovov = np.ascontiguousarray(eri.transpose(1, 0, 3, 2) if swap else eri)
    return _pair_energy(ovov, hf.mo_energy[:nocc], hf.mo_energy[nocc:])


class Differences(NamedTuple):
    """Energies (Ha) indexed by step, sign, atom, axis and three gradients (Ha/Bohr)."""

    energies: np.ndarray
    coarse: np.ndarray
    fine: np.ndarray
    extrapolated: np.ndarray


def correlation_gradient(mol, h=0.002, *, energy=correlation_energy):
    """Differentiate energy(mol) in Ha at steps h and h/2 in Bohr, with signs (-, +).

    Raise ValueError before evaluating any energy if displaced coordinates
    are nonfinite or coincide with one another or the original coordinate.
    """
    coords = mol.atom_coords()
    if not np.isfinite(coords).all() or not np.isfinite(h) or h <= 0:
        raise ValueError("Expected finite coordinates and a positive finite step in Bohr")
    steps = np.array([h, h / 2], dtype=coords.dtype)[:, None, None]
    with np.errstate(over="ignore"):
        minus, plus = coords - steps, coords + steps
    points = np.stack((minus, plus), axis=1)
    ordered = (minus[0] < minus[1]) & (minus[1] < coords) & (coords < plus[1]) & (plus[1] < plus[0])
    if not np.isfinite(points).all() or not ordered.all():
        raise ValueError("Choose h so both signed displacements at h and h/2 give distinct finite coordinates")

    values = np.empty_like(points)
    for (k, side, atom, axis), point in np.ndenumerate(points):
        displaced = coords.copy()
        displaced[atom, axis] = point
        values[k, side, atom, axis] = energy(mol.set_geom_(displaced, unit="Bohr", inplace=False))
    coarse, fine = (values[:, 1] - values[:, 0]) / 2 / steps
    extrapolated = (4 * fine - coarse) / 3
    if not np.isfinite(extrapolated).all():
        raise ArithmeticError("Nonfinite correlation gradient")
    return Differences(values, coarse, fine, extrapolated)
