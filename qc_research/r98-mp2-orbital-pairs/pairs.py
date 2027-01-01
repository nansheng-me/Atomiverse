"""Ordered occupied-pair MP2 correlation energies for real canonical RHF."""

from itertools import product

import numpy as np


def _orbitals(eps, ovov):
    if np.iscomplexobj(eps) or np.iscomplexobj(ovov):
        raise ValueError("Real RHF energies and integrals are required")
    eps = np.asarray_chkfinite(eps, dtype=float)
    ovov = np.asarray_chkfinite(ovov, dtype=float)
    nocc, nvir, nj, nb = ovov.shape
    if (nocc, nvir) != (nj, nb) or min(nocc, nvir) == 0 or eps.shape != (nocc + nvir,):
        raise ValueError("Expected (i,a,j,b) integrals and occupied then virtual energies")
    occ, vir = eps[:nocc], eps[nocc:]
    if occ.max() >= vir.min():
        raise ValueError("Expected a positive occupied-virtual gap")
    return occ, vir, ovov


def closed_shell_pairs(eps, ovov):
    """Return OS and SS matrices in Ha from eps and (ia|jb) in Ha."""
    occ, vir, ovov = _orbitals(eps, ovov)
    gaps = occ[:, None] - vir
    pairs = np.empty((2, occ.size, occ.size))
    for i, slab in enumerate(ovov):
        g = slab.swapaxes(0, 1)  # j, a, b
        inverse = 1.0 / (gaps[i, :, None] + gaps[:, None, :])
        antisym = g - g.swapaxes(1, 2)
        pairs[0, i] = np.einsum("jab,jab,jab->j", g, g, inverse)
        pairs[1, i] = 0.5 * np.einsum("jab,jab,jab->j", antisym, antisym, inverse)
    return pairs


def spin_pairs(eps, ovov):
    """Sum spin-orbital excitations explicitly into OS and SS matrices in Ha."""
    occ, vir, ovov = _orbitals(eps, ovov)
    pairs = np.zeros((2, occ.size, occ.size))
    for a, b in product(range(vir.size), repeat=2):
        delta = (occ[:, None] - vir[a]) + (occ[None, :] - vir[b])
        for sigma, tau, u, v in product(range(2), repeat=4):
            direct = sigma == u and tau == v
            exchange = sigma == v and tau == u
            if not (direct or exchange):
                continue
            w = ovov[:, a, :, b] if direct else 0.0
            if exchange:
                w = w - ovov[:, b, :, a]
            pairs[int(sigma == tau)] += w**2 / (4 * delta)
    return pairs
