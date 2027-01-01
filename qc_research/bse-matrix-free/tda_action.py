"""Matrix-free, closed-shell Tamm–Dancoff action on an orthonormal site basis."""

import numpy as np


def tda_action(occupied, empty, gaps, bare, screened, x, *, spin, block=64):
    """Apply the static BSE to one vector or a block of trial columns on CPU.

    occupied[G,o] and empty[G,v] are orthonormal orbital columns. Supply
    positive gaps[o,v], bare[G,G] and screened[G,G] in Ha. Both interactions
    must be real symmetric. x[o*v] or x[o*v,R] uses p = i*v+a. Return
    complex128 in Ha with the same shape as x. spin is 'singlet' or 'triplet'.
    block is the positive number of electron-site rows per tile.
    """
    if not isinstance(spin, str) or spin not in ("singlet", "triplet"):
        raise ValueError("spin must be 'singlet' or 'triplet'")
    if isinstance(block, bool) or not isinstance(block, int | np.integer) or block < 1:
        raise ValueError("block must be a positive integer")
    block = int(block)
    occupied, empty, x = (np.asarray_chkfinite(a, dtype=np.complex128) for a in (occupied, empty, x))
    if occupied.ndim != 2 or empty.ndim != 2 or empty.shape[0] != occupied.shape[0]:
        raise ValueError("expected occupied[G,o] and empty[G,v] on the same sites")
    sites, nocc = occupied.shape
    nvir = empty.shape[1]
    if not nocc or not nvir or sites < nocc + nvir:
        raise ValueError("need nonempty orbital spaces with o+v <= G")
    if x.ndim not in (1, 2) or x.shape[0] != nocc * nvir or not x.size:
        raise ValueError("expected one or more trial columns of length o*v")
    if any(np.iscomplexobj(a) for a in (gaps, bare, screened)):
        raise ValueError("gaps and interactions must be real")
    gaps = np.asarray_chkfinite(gaps, dtype=float)
    if gaps.shape != (nocc, nvir) or np.any(gaps <= 0):
        raise ValueError("expected positive gaps[o,v]")
    bare, screened = (np.asarray(a, dtype=float) for a in (bare, screened))
    starts = range(0, sites, block)
    for interaction in (bare, screened):
        if interaction.shape != (sites, sites):
            raise ValueError("expected site interactions of shape (G,G)")
        for start in starts:
            rows = slice(start, start + block)
            tile = interaction[rows]
            if not np.isfinite(tile).all() or not np.array_equal(tile, interaction.T[rows]):
                raise ValueError("site interactions must be finite and symmetric")

    trials = np.ascontiguousarray(x.T).reshape(-1, nocc, nvir)
    result = gaps * trials
    holes = np.ascontiguousarray(occupied)
    electrons = np.ascontiguousarray(empty)
    hole_bra = holes.conj().T
    if spin == "singlet":
        contact = np.empty((len(trials), sites), dtype=complex)
    for start in starts:
        rows = slice(start, start + block)
        e = electrons[rows]
        # T[r,g,h] = sum_ia E[g,a] X[r,i,a] O[h,i]* for this row tile.
        pair = (trials @ e.T).swapaxes(1, 2) @ hole_bra
        if spin == "singlet":
            contact[:, rows] = pair[:, :, rows].diagonal(axis1=1, axis2=2)
        pair *= screened[rows]
        result -= (pair @ holes).swapaxes(1, 2) @ e.conj()

    if spin == "singlet":
        for start in starts:
            rows = slice(start, start + block)
            # Slice before matmul so packing or complex promotion stays within the tile.
            field = contact @ bare[rows].T
            result += 2 * ((holes[rows].T * field[:, None, :]) @ electrons[rows].conj())
    return result.reshape(len(trials), -1).T.reshape(x.shape)
