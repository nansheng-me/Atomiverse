"""CPU harmonic isotope shifts for a bent triatomic at fixed geometry."""

from itertools import permutations
from math import pi, sqrt
from typing import NamedTuple

import numpy as np

# Vibrational constants from include/atomiverse/cpu/vibration/nist_constants.h.
_BOHR_M = 0.52917721092e-10
_U_KG = 1e-3 / 6.022140857e23
_HARTREE_J = (6.626070040e-34 / (2 * pi)) ** 2 / (9.10938356e-31 * _BOHR_M**2)
_WAVENUMBER = sqrt(_HARTREE_J / (_U_KG * _BOHR_M**2)) / (2 * pi * 100 * 299792458)
_MODE_ORDERS = np.array(list(permutations(range(3))))


def _array(value, shape, name):
    """Validate a real, finite float64 array with exact dimensions."""
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return result


def _frequencies(values):
    frequencies = _array(values, (3,), "frequencies")
    if np.any(frequencies <= 0):
        raise ValueError("Expected positive frequencies")
    return frequencies


class Spectrum(NamedTuple):
    """Three wavenumbers (cm^-1) and corresponding mass-normalized Cartesian columns (9, 3)."""

    frequency_cm: np.ndarray
    modes: np.ndarray


class BentTriatomic:
    """Reuse one atom-major geometry (angstrom) and Cartesian Hessian (Eh/bohr^2)."""

    def __init__(self, xyz_angstrom, hessian):
        xyz = _array(xyz_angstrom, (3, 3), "geometry")
        k = _array(hessian, (9, 9), "Hessian")
        if not np.allclose(k, k.T, rtol=0, atol=1e-12):
            raise ValueError("Hessian must be symmetric")
        self._k = (k + k.T) / 2
        # Near linearity, subtracting O in float64 can erase the bend
        # before the cross product resolves the molecular plane.
        extended_bonds = np.subtract(xyz[1:], xyz[0], dtype=np.longdouble)
        bonds = extended_bonds.astype(np.float64)
        if np.linalg.matrix_rank(bonds) < 2:
            raise ValueError("Expected a bent triatomic with distinct atoms")
        normal = np.cross(*extended_bonds)
        normal = np.asarray(normal / np.linalg.norm(normal), dtype=np.float64)
        lengths = np.linalg.norm(bonds, axis=1)
        u, v = bonds / lengths[:, None]
        # The angle gradient stays independent of both stretches as the
        # angle approaches pi, where the third distance loses the bend.
        gradients = np.zeros((3, 3, 3))
        gradients[0, 1] = u
        gradients[1, 2] = v
        gradients[2, 1] = np.cross(u, normal) / lengths[0]
        gradients[2, 2] = np.cross(normal, v) / lengths[1]
        gradients[:, 0] = -gradients[:, 1:].sum(axis=1)
        self._b = gradients.reshape(3, 9)

    def spectrum(self, masses_u):
        """Project onto mass-orthonormal vibrations for three masses in u."""
        masses = _array(masses_u, (3,), "masses")
        if np.any(masses <= 0):
            raise ValueError("Masses must be positive")
        root_mass = np.repeat(np.sqrt(masses), 3)[:, None]
        q, _ = np.linalg.qr(self._b.T / root_mass)
        basis = q / root_mass
        values, coefficients = np.linalg.eigh(basis.T @ self._k @ basis)
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("Expected three positive vibrational eigenvalues")
        return Spectrum(np.sqrt(values) * _WAVENUMBER, basis @ coefficients)


def match_modes(h: Spectrum, d: Spectrum) -> Spectrum:
    """Return D frequencies and vectors in H order using squared Cartesian overlap."""
    _frequencies(h.frequency_cm)
    d_cm = _frequencies(d.frequency_cm)
    h_modes = _array(h.modes, (9, 3), "H modes")
    d_modes = _array(d.modes, (9, 3), "D modes")
    h_norm = np.linalg.norm(h_modes, axis=0)
    d_norm = np.linalg.norm(d_modes, axis=0)
    if np.any(h_norm == 0) or np.any(d_norm == 0):
        raise ValueError("Expected nonzero modes")
    overlap = ((h_modes / h_norm).T @ (d_modes / d_norm)) ** 2
    # All six assignments are needed to check uniqueness, including row ties.
    scores = overlap[np.arange(3), _MODE_ORDERS]
    totals = scores.sum(axis=1)
    runner_up, best = np.argsort(totals)[-2:]
    if totals[best] - totals[runner_up] <= 1e-12:
        raise ValueError("Ambiguous mode assignment")
    if np.any(scores[best] <= 1e-12):
        raise ValueError("No overlap for a matched mode")
    order = _MODE_ORDERS[best]
    return Spectrum(d_cm[order], d_modes[:, order])


def isotope_shifts(h_cm, d_cm):
    """Return H minus D in cm^-1 and D/H for three already paired modes."""
    h, d = _frequencies(h_cm), _frequencies(d_cm)
    return h - d, d / h
