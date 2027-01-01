"""Constrained Cartesian normal modes of bent water, in atom-major xyz order."""

from dataclasses import dataclass
from itertools import permutations

import numpy as np
from scipy.linalg import eigh, null_space, orth, subspace_angles
from scipy.sparse.csgraph import connected_components

RADIUS = 1.81
ANGLE_DEG = 104.5
OXYGEN, H, D = 15.99491461957, 1.00782503223, 2.01410177812
FIELD = (0.55, 0.55, 0.06)
# SI values from pyscf/data/nist.py in PySCF 2.15.1.
HARTREE_J, AMU_KG, BOHR_M, LIGHT_M_S = 4.359744644911914e-18, 1.660539040427164e-27, 5.2917721092e-11, 299792458
CM_FACTOR = np.sqrt(HARTREE_J / (AMU_KG * BOHR_M**2)) / (2 * np.pi * 100 * LIGHT_M_S)


def water(field=FIELD):
    """Return equilibrium positions (bohr), internal gradients B and Hessian (Eh/bohr²)."""
    half = np.deg2rad(ANGLE_DEG) / 2
    x, z = np.sin(half), np.cos(half)
    u, v = np.array([[x, 0, z], [-x, 0, z]])
    xyz = RADIUS * np.array([np.zeros(3), u, v])
    c, s = u @ v, np.linalg.norm(np.cross(u, v))
    gradients = np.zeros((3, 3, 3))
    gradients[0, 1:] = np.array([u, v]) / np.sqrt(2)
    gradients[1, 1:] = np.array([u, -v]) / np.sqrt(2)
    gradients[2, 1:] = [(c * u - v) / s, (c * v - u) / s]
    gradients[:, 0] = -gradients[:, 1:].sum(axis=1)
    b = gradients.reshape(3, 9)
    return xyz, b, (b.T * field) @ b


def rigid_columns(xyz, masses):
    """Translations and rotations about the mass center, without mass weighting."""
    centered = xyz - np.average(xyz, weights=masses, axis=0)
    axes = np.eye(3)
    rotations = np.cross(axes[:, None], centered).reshape(3, 9).T
    return np.column_stack((np.tile(axes, (3, 1)), rotations))


@dataclass(frozen=True)
class Modes:
    """Squared frequencies (Eh/u/bohr²) and mass-orthonormal Cartesian columns."""

    roots: np.ndarray
    vectors: np.ndarray

    @property
    def cm(self):
        """Positive wavenumbers in inverse centimeters."""
        return CM_FACTOR * np.sqrt(self.roots)


def solve(xyz, masses, hessian):
    """Solve on the mass-orthogonal complement of six rigid motions."""
    masses = np.asarray(masses, dtype=float)
    if masses.shape != (3,) or not np.all(np.isfinite(masses) & (masses > 0)):
        raise ValueError("expected three finite positive masses in u")
    xyz, k = np.asarray(xyz, dtype=float), np.asarray(hessian, dtype=float)
    if xyz.shape != (3, 3) or k.shape != (9, 9):
        raise ValueError("expected (3, 3) positions and a (9, 9) Hessian")
    if not np.allclose(k, k.T, rtol=0, atol=1e-14):
        raise ValueError("the Hessian must be symmetric")
    mass = np.repeat(masses, 3)[:, None]
    z = null_space((mass * rigid_columns(xyz, masses)).T)
    if z.shape[1] != 3:
        raise ValueError("bent water requires six independent rigid motions")
    roots, y = eigh(z.T @ k @ z, z.T @ (mass * z), type=1, driver="gvd")
    if not np.all(roots > 0):
        raise ValueError("expected three positive vibrational roots")
    return Modes(roots, z @ y)


def _projectors(modes, b):
    """Give each member of a close group the same unit-trace internal projector."""
    roots = modes.roots
    close = abs(roots[:, None] - roots) <= 1e-6 * np.maximum(roots[:, None], roots)
    count, labels = connected_components(close, directed=False)
    internal = b @ modes.vectors
    projectors = np.empty((len(roots), internal.shape[0] ** 2))
    for group in range(count):
        members = labels == group
        columns = internal[:, members]
        q = orth(columns)
        if q.shape[1] != columns.shape[1]:
            raise ValueError("dependent internal mode columns")
        projectors[members] = (q @ q.T).ravel() / q.shape[1]
    return projectors


def track(reference, candidate, b):
    """Yield matched index sets in common atom order, leaving close or tied modes unresolved."""
    overlap = _projectors(reference, b) @ _projectors(candidate, b).T
    indices = np.arange(len(reference.roots))
    orders = np.array(list(permutations(indices)))
    scores = overlap[indices, orders].sum(axis=1)

    # Keep every optimal edge. Modes sharing a possible partner cannot be separated.
    links = np.zeros_like(overlap, dtype=bool)
    links[indices, orders[scores >= scores.max() - 1e-12]] = True
    count, labels = connected_components(links @ links.T, directed=False)
    for group in range(count):
        members = labels == group
        yield np.flatnonzero(members), np.flatnonzero(links[members].any(axis=0))


def check_span(left, right, masses):
    """Reject inequivalent Cartesian mode spans for the same isotope and atom order."""
    weight = np.sqrt(np.repeat(masses, 3))[:, None]
    angles = subspace_angles(weight * left, weight * right)
    if angles.size != left.shape[1] or angles.size != right.shape[1] or not np.all(angles <= 1e-9):
        raise ValueError("inconsistent mass-weighted mode spans")
