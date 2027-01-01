"""Canonical restricted MP2 on the CPU, with energies in Hartree."""

import numpy as np


def denominators(eps, nocc):
    """Return float64 D[i, j, a, b] in Ha for the first nocc orbitals occupied.

    Both spaces must be nonempty. Raise ValueError for masked entries in eps
    or nocc, invalid energies or counts, nonpositive occupied-to-virtual gaps
    or overflow in binary64 arithmetic.
    """
    if np.ma.is_masked(eps) or np.ma.is_masked(nocc):
        raise ValueError("eps and nocc must contain no masked values")
    energies = np.asarray(eps)
    count = np.asarray(nocc)
    if energies.ndim != 1 or energies.dtype.kind not in "iuf":
        raise ValueError("eps must be a real vector in Hartree")
    if count.ndim or count.dtype.kind not in "iu" or not 0 < int(count) < energies.size:
        raise ValueError("nocc must be an integer between 1 and len(eps) - 1")

    nocc = int(count)
    with np.errstate(over="raise", invalid="raise"):
        try:
            energies = energies.astype(np.float64, copy=False)
            if not np.isfinite(energies).all():
                raise ValueError("eps must contain only finite energies")
            occupied, virtual = energies[:nocc], energies[nocc:]
            if occupied.max() >= virtual.min():
                raise ValueError("every occupied-to-virtual gap must be positive")
            delta = occupied[:, None] - virtual[None, :]
            return delta[:, None, :, None] + delta[None, :, None, :]
        except FloatingPointError as exc:
            raise ValueError("orbital energy or denominator exceeds float64 range") from exc
