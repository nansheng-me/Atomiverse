"""Unscaled canonical closed-shell MP2 correlation energies on the CPU."""

import numpy as np


def spin_energies(eps, ovov):
    """Return (opposite spin, same spin) in Ha from real RHF energies and (ia|jb).

    eps lists occupied then virtual spatial orbital energies in Ha. ovov is
    the chemist's Coulomb tensor in Ha with shape (nocc, nvir, nocc, nvir).
    Both spaces must be nonempty with a strictly positive gap.
    """
    eps = np.asarray(eps)
    ovov = np.asarray(ovov)
    if eps.dtype.kind not in "iuf" or ovov.dtype.kind not in "iuf":
        raise ValueError("Expected real orbital energies and integrals")
    if ovov.ndim != 4 or ovov.shape[:2] != ovov.shape[2:] or not ovov.size:
        raise ValueError("Expected nonempty ovov with shape (nocc, nvir, nocc, nvir)")
    nocc, nvir = ovov.shape[:2]
    if eps.shape != (nocc + nvir,):
        raise ValueError("Expected one energy per occupied and virtual orbital")
    eps = np.asarray_chkfinite(eps, dtype=np.float64)
    if eps[:nocc].max() >= eps[nocc:].min():
        raise ValueError("Expected a positive occupied-to-virtual gap")

    opposite = same = 0.0
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        d = eps[:nocc, None] - eps[None, nocc:]
        for i, block in enumerate(ovov):
            # Work in (a, j, b) order, keeping the innermost virtual index contiguous.
            direct = np.asarray_chkfinite(block, dtype=np.float64, order="C")
            weight = d[i, :, None, None] + d[None, :, :]
            np.reciprocal(weight, out=weight)
            opposite += np.einsum("ajb,ajb,ajb->", direct, direct, weight)
            antisym = direct - direct.swapaxes(0, 2)
            same += np.einsum("ajb,ajb,ajb->", antisym, antisym, weight)
    if not np.isfinite([opposite, same]).all():
        raise FloatingPointError("Nonfinite MP2 spin energy")
    return float(opposite), float(0.5 * same)
