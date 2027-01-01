"""Frozen-core CASCI for one alpha and one beta electron in real orbitals."""

from typing import NamedTuple

import numpy as np


class RotationResult(NamedTuple):
    """Common core shift and per-rotation energies, integrals and CI matrices in Hartree."""

    core: float
    active: np.ndarray
    total: np.ndarray
    f: np.ndarray
    g: np.ndarray
    hamiltonian: np.ndarray


def _real(values):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError("Expected real numeric inputs")
    return np.asarray_chkfinite(array, dtype=np.float64)


def _hamiltonian(f, g):
    """Assemble H[pq,rs] in alpha-major order, with the rotation index first."""
    n = f.shape[-1]
    eye = np.eye(n)
    matrix = np.einsum("bpr,qs->bpqrs", f, eye, order="C")
    matrix += g.swapaxes(2, 3)
    matrix += np.einsum("pr,bqs->bpqrs", eye, f)
    return matrix.reshape(-1, n * n, n * n)


def solve(h, g, enuc, ncore, rotations):
    """Solve a batch of active rotations from retained MO integrals in Hartree.

    The first ncore orbitals are doubly occupied. The rest span the active space.
    Supply chemists' g[p,r,q,s] = (pr|qs), scalar nuclear repulsion and a
    nonempty stack of real orthogonal matrices acting on the right of the MOs.
    """
    h, g, enuc, u = map(_real, (h, g, enuc, rotations))
    if h.ndim != 2 or h.shape[0] != h.shape[1] or g.shape != h.shape * 2 or enuc.ndim:
        raise ValueError("Expected square h, matching rank-four g and scalar enuc")
    m = len(h)
    if isinstance(ncore, bool) or not isinstance(ncore, (int, np.integer)) or not 0 <= ncore < m:
        raise ValueError("ncore must be an integer leaving at least one active orbital")
    n = m - int(ncore)
    if u.ndim != 3 or not len(u) or u.shape[1:] != (n, n):
        raise ValueError("Expected a nonempty batch of square active rotations")
    ut = u.swapaxes(1, 2)
    if not np.allclose(ut @ u, np.eye(n), atol=1e-12, rtol=0):
        raise ValueError("Active rotations must be orthogonal")

    c, a = slice(None, ncore), slice(ncore, None)
    core_g = g[c, c, c, c]
    core = float(enuc + 2 * h[c, c].trace() + 2 * np.einsum("iijj", core_g) - np.einsum("ijji", core_g))
    f = h[a, a] + 2 * np.einsum("prii->pr", g[a, a, c, c]) - np.einsum("piir->pr", g[a, c, c, a])
    f = ut @ f @ u
    # Contract one orbital index at a time. Greedy paths can pair two rotations
    # first for large batches, making the next contraction sixth order in n.
    path = ["einsum_path", (0, 1), (0, 3), (0, 2), (0, 1)]
    rotated = np.einsum("ijkl,bip,bjr,bkq,bls->bprqs", g[a, a, a, a], u, u, u, u, optimize=path)
    matrix = _hamiltonian(f, rotated)
    if not np.allclose(matrix, matrix.swapaxes(1, 2), atol=1e-11, rtol=0):
        raise ValueError("Integrals must give a symmetric Hamiltonian")
    active = np.linalg.eigvalsh(matrix)[:, 0]
    return RotationResult(core, active, core + active, f, rotated, matrix)
