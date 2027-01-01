"""CPU projection onto bond-centered Gaussians in a finite plane-wave basis."""

from typing import NamedTuple

import numpy as np

BOHR_ANG = 0.529177210903
SI_CENTERS = (5.43 / (8 * BOHR_ANG)) * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])


class Projection(NamedTuple):
    """One k point's raw overlap A, descending spectrum, polar gauge Q and orbitals W."""

    overlap: np.ndarray
    singular_values: np.ndarray
    gauge: np.ndarray
    orbitals: np.ndarray


def project(q, occupied, centers, *, k):
    """Project (g,m) occupied columns at label k onto m Gaussian centers in bohr.

    q contains the g Cartesian k+G rows in inverse bohr. The Gaussian exponent
    is 1 inverse square angstrom. Reject a raw minimum singular value <= 0.01.
    """
    if np.iscomplexobj(q) or np.iscomplexobj(centers):
        raise ValueError("q and centers must be real")
    q = np.asarray_chkfinite(q, dtype=np.float64, order="C")
    centers = np.asarray_chkfinite(centers, dtype=np.float64, order="C")
    c = np.asarray_chkfinite(occupied, dtype=np.complex128, order="C")
    if c.ndim != 2 or not 0 < c.shape[1] <= c.shape[0]:
        raise ValueError("expected (g,m) occupied columns with g >= m > 0")
    g, m = c.shape
    if q.shape != (g, 3) or centers.shape != (m, 3):
        raise ValueError("expected (g,3) wave vectors and (m,3) centers")
    adjoint = c.conj().T
    if not np.max(np.abs(adjoint @ c - np.eye(m))) < 1e-8:
        raise ValueError(f"k={k}: occupied columns must be orthonormal")

    radial = np.einsum("ij,ij->i", q, q) / (4 * BOHR_ANG**2)
    min_radial = radial.min()
    phases = q @ centers.T
    if not np.exp(-min_radial) > 0 or not np.isfinite(phases).all():
        raise ValueError(f"k={k}: expected finite nonzero Gaussian norms")
    # Cancel the common scale before subnormal rounding can change the ratios.
    envelope = np.exp(min_radial - radial)
    envelope /= np.linalg.norm(envelope)
    trials = envelope[:, None] * np.exp(-1j * phases)
    overlap = adjoint @ trials
    left, spectrum, right_h = np.linalg.svd(overlap, full_matrices=False)
    if not spectrum[-1] > 0.01:
        raise ValueError(f"k={k}: s_min={spectrum[-1]:.17g} must exceed 0.01")
    gauge = left @ right_h
    return Projection(overlap, spectrum, gauge, c @ gauge)


def weakest_overlap(projections):
    """Return (k, s_min) for the weakest point in an iterable of (k, Projection)."""
    return min(((k, float(p.singular_values[-1])) for k, p in projections), key=lambda pair: pair[1])
