"""Track real CAS(2,2) singlets in a common orthonormal orbital basis."""

from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment


class Roots(NamedTuple):
    """Energy ranks, Hartree energies, signed columns and adjacent matched overlaps."""

    indices: np.ndarray
    energies: np.ndarray
    vectors: np.ndarray
    overlaps: np.ndarray


class Pair(NamedTuple):
    """Unlabelled pair energies, projectors, adjacent traces and the isolated root."""

    spectrum: np.ndarray
    projectors: np.ndarray
    traces: np.ndarray
    spectator: Roots


def solve(grid, g):
    """Return energies (frames, 3) in Hartree and real CI columns (frames, 3, 3)."""
    x = np.asarray(grid, dtype=float)
    # In (u, v, n) the unit-energy spectator stays exactly decoupled.
    # Mixing it in before diagonalization amplifies roundoff at small gaps.
    h = np.zeros((len(x), 3, 3))
    h[:, 0, 0], h[:, 1, 1] = g * x, -g * x
    h[:, 0, 1] = h[:, 1, 0] = g
    h[:, 2, 2] = 1.0
    energies, columns = np.linalg.eigh(h)

    phi = np.arctan(x / 8)
    c, s = np.cos(phi), np.sin(phi)
    basis = np.zeros_like(h)
    basis[:, 0, 0] = basis[:, 2, 2] = c
    basis[:, 1, 1] = 1.0
    basis[:, 2, 0], basis[:, 0, 2] = s, -s
    return energies, basis @ columns


def _align(energies, vectors, ranks):
    # The squared assignment is independent of earlier signs and label permutations.
    adjacent = vectors[:-1].mT @ vectors[1:]
    order = np.empty(energies.shape, dtype=int)
    order[0] = np.arange(len(ranks))
    for i, matrix in enumerate(adjacent):
        _, cols = linear_sum_assignment(matrix**2, maximize=True)
        order[i + 1] = cols[order[i]]

    matched = adjacent[np.arange(len(adjacent))[:, None], order[:-1], order[1:]]
    # Budget D eps for each of two computed unit vectors and their dot product.
    zero_bound = 3 * vectors.shape[1] * np.finfo(float).eps
    if np.any(np.abs(matched) <= zero_bound):
        raise ValueError("Zero overlap leaves the sign undetermined")
    # Equal magnitudes can round one float apart. Prefer the earlier basis component.
    magnitudes = np.abs(vectors[0])
    threshold = np.nextafter(magnitudes.max(axis=0), 0.0)
    pivots = (magnitudes >= threshold).argmax(axis=0)
    anchors = vectors[0, pivots, order[0]]
    signs = np.sign(anchors) * np.cumulative_prod(np.sign(matched), axis=0, include_initial=True)
    return Roots(
        ranks[order],
        np.take_along_axis(energies, order, axis=1),
        np.take_along_axis(vectors, order[:, None, :], axis=2) * signs[:, None, :],
        np.abs(matched),
    )


def track(energies, vectors, gap=1e-6):
    """Track isolated roots or one persistent pair separated by less than gap (Hartree).

    Orient each initial isolated root by its first maximum-magnitude
    component, treating adjacent float64 magnitudes as tied.
    Raise ValueError if any CI Gram matrix differs from identity by more
    than 1e-12 in any entry or a matched overlap has magnitude at most
    nine float64 epsilons, leaving the sign unresolved.
    """
    if np.iscomplexobj(energies) or np.iscomplexobj(vectors):
        raise ValueError("Expected real singlets")
    e, c = np.asarray(energies, dtype=float), np.asarray(vectors, dtype=float)
    if e.ndim != 2 or not len(e) or e.shape[1] != 3 or c.shape != (*e.shape, 3):
        raise ValueError("Expected three CI columns per frame on a nonempty scan")
    if not (np.isfinite(e).all() and np.isfinite(c).all() and np.isfinite(gap) and gap > 0):
        raise ValueError("Expected finite inputs and a positive gap threshold")
    if not np.allclose(c.mT @ c, np.eye(3), atol=1e-12, rtol=0):
        raise ValueError("Expected orthonormal CI columns in every frame")
    sort = e.argsort(axis=1)
    e = np.take_along_axis(e, sort, axis=1)
    c = np.take_along_axis(c, sort[:, None, :], axis=2)
    close = np.diff(e, axis=1) < gap
    ranks = np.arange(3)
    if not close.any():
        return _align(e, c, ranks)
    if not np.all(close == close[0]) or close[0].all():
        raise ValueError("Expected a single persistent pair at the same energy ranks")
    start = int(close[0].argmax())
    pair = slice(start, start + 2)
    spectator = slice(2, 3) if start == 0 else slice(0, 1)
    q = c[:, :, pair]
    traces = np.sum((q[:-1].mT @ q[1:]) ** 2, axis=(1, 2))
    return Pair(e[:, pair], q @ q.mT, traces, _align(e[:, spectator], c[:, :, spectator], ranks[spectator]))
