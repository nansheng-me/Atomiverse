"""Spin-summed one-particle densities for a canonical closed shell."""

import numpy as np


def densities(energies, eri, nocc):
    """Return (unrelaxed RMP2, normalized through second order) in real MO space.

    Supply orbital energies and chemist's (pq|rs) integrals in Hartree.
    The first nocc spatial orbitals are doubly occupied.
    """
    if np.iscomplexobj(energies) or np.iscomplexobj(eri):
        raise ValueError("Real orbitals are required")
    eps = np.asarray(energies, dtype=np.float64)
    g = np.asarray(eri, dtype=np.float64)
    if eps.ndim != 1 or g.shape != (eps.size,) * 4 or not 0 < nocc < eps.size:
        raise ValueError("Expected an energy vector, matching rank-four ERIs and both orbital spaces")

    o, v = slice(None, nocc), slice(nocc, None)
    gap = np.subtract.outer(eps[o], eps[v])
    if not np.all(gap < 0):
        raise ValueError("Occupied orbitals must lie below all virtual orbitals")

    # Keep amplitudes in the same (ia|jb) order as the integrals.
    t = np.add.outer(gap, gap)
    np.divide(g[o, v, o, v], t, out=t)
    weighted = 2 * t - t.swapaxes(1, 3)

    unrelaxed = np.zeros((eps.size, eps.size))
    unrelaxed[o, o] = 2 * (np.eye(nocc) - np.einsum("iamb,jamb->ij", weighted, t, optimize=True))
    unrelaxed[v, v] = 2 * np.einsum("iajc,ibjc->ab", weighted, t, optimize=True)

    # Project the interaction on first-order doubles onto singly excited states.
    particle = np.einsum("aemf,iemf->ia", g[v, v, o, v], weighted, optimize=True)
    hole = np.einsum("mine,mane->ia", g[o, o, o, v], weighted, optimize=True)
    full = unrelaxed.copy()
    full[o, v] = 2 * (particle - hole) / gap
    full[v, o] = full[o, v].T
    return unrelaxed, full
