"""One canonical restricted CC2 singles step on the CPU."""

import numpy as np


def singles_update(eps, eri, t1, t2):
    """Return dimensionless unmixed t1new[i,a] from old t1[i,a] and t2[i,j,a,b].

    eps and chemists' eri[p,q,r,s] are in Hartree, with occupied orbitals
    first. Require real finite data, a positive gap and pair symmetry.
    """
    inputs = []
    for name, value in (("eps", eps), ("eri", eri), ("t1", t1), ("t2", t2)):
        array = np.asarray(value)
        if array.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be real numeric data")
        inputs.append(np.asarray_chkfinite(array, dtype=np.float64))
    eps, eri, t1, t2 = inputs
    if t1.ndim != 2 or not t1.size:
        raise ValueError("expected nonempty t1[occ,vir]")
    occ, vir = t1.shape
    n = occ + vir
    if eps.shape != (n,) or eri.shape != (n,) * 4 or t2.shape != (occ, occ, vir, vir):
        raise ValueError("expected eps[n], eri[n,n,n,n], t2[occ,occ,vir,vir] consistent with t1")
    o, v = slice(None, occ), slice(occ, None)
    denom = eps[o, None] - eps[None, v]
    if np.any(denom >= 0):
        raise ValueError("a positive occupied-to-virtual gap is required")
    if np.max(np.abs(t2 - t2.transpose(1, 0, 3, 2))) > 1e-12:
        raise ValueError("expected t2[ijab] = t2[jiba]")
    # Limit differences to one slab. Pair interchange needs only p <= r,
    # including p == r where q and s can still differ.
    pairs = eri.transpose(2, 3, 0, 1)
    for p in range(n):
        if (
            np.max(np.abs(eri[p, p:] - eri[p:, p])) > 1e-12
            or np.max(np.abs(eri[p] - eri[p].swapaxes(1, 2))) > 1e-12
            or np.max(np.abs(eri[p, :, p:] - pairs[p, :, p:])) > 1e-12
        ):
            raise ValueError("expected chemists' ERI symmetry")

    tau = np.einsum("ic,kd->ikcd", t1, t1, order="C")
    tau += t2
    ovov = eri[o, v, o, v]
    g = 2 * ovov - ovov.swapaxes(1, 3)
    foo = np.einsum("kcld,ilcd->ki", g, tau, optimize=True)
    fvv = -np.einsum("kcld,klad->ac", g, tau, optimize=True)
    fov = np.einsum("kcld,ld->kc", g, t1)

    numerator = t1 @ fvv.T - foo.T @ t1
    numerator += 2 * np.einsum("kc,kica->ia", fov, t2)
    numerator -= np.einsum("kc,ikca->ia", fov, t2)
    numerator += (t1 @ fov.T) @ t1
    numerator += 2 * np.einsum("kcai,kc->ia", eri[o, v, v, o], t1)
    numerator -= np.einsum("kiac,kc->ia", eri[o, o, v, v], t1)

    # Exchange c,d (or k,l) on tau to avoid a second pass over each ERI block.
    ovvv, ovoo = eri[o, v, v, v], eri[o, v, o, o]
    numerator += np.einsum("kdac,ikcd->ia", ovvv, 2 * tau - tau.swapaxes(2, 3), optimize=True)
    numerator -= np.einsum("lcki,klac->ia", ovoo, 2 * tau - tau.swapaxes(0, 1), optimize=True)
    return numerator / denom
