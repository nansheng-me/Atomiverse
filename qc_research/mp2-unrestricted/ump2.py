"""Opposite-spin correlation for a canonical unrestricted reference."""

import numpy as np


def opposite_spin_energy(eps_alpha, eps_beta, nocc_alpha, nocc_beta, ovov):
    """Return the unscaled UMP2 opposite-spin energy in Hartree on the CPU.

    Each real energy vector starts with its occupied orbitals. The real mixed
    integrals (iα aα | Jβ Bβ) have axes (occα, virα, occβ, virβ). All inputs
    with energy units are in Hartree. Each spin must have a positive gap.
    """
    gaps = []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for energies, count in ((eps_alpha, nocc_alpha), (eps_beta, nocc_beta)):
            eps = np.asarray(energies)
            if eps.ndim != 1 or eps.dtype.kind not in "iuf":
                raise ValueError("expected a real orbital energy vector for each spin")
            if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or not 0 < count < eps.size:
                raise ValueError("each integer occupied count must leave both occupied and virtual orbitals")
            eps = np.asarray_chkfinite(eps, dtype=np.float64)
            gap = eps[:count, None] - eps[None, count:]
            if np.any(gap >= 0):
                raise ValueError("every virtual energy must exceed every occupied energy of its spin")
            gaps.append(gap)

        alpha, beta = gaps
        block = np.asarray(ovov)
        shape = alpha.shape + beta.shape
        if block.shape != shape or block.dtype.kind not in "iuf":
            raise ValueError(f"expected real mixed integrals with shape {shape} in (i,a,J,B) order")
        block = np.ascontiguousarray(block, dtype=np.float64)
        work = np.empty(shape[1:], dtype=np.float64)
        energy = 0.0
        for row, integrals in zip(alpha, block, strict=True):
            if not np.isfinite(integrals).all():
                raise ValueError("mixed integrals must be finite")
            np.add(row[:, None, None], beta, out=work)
            np.divide(integrals, work, out=work)
            energy += np.einsum("ajb,ajb->", integrals, work)

    if not np.isfinite(energy):
        raise FloatingPointError("nonfinite opposite-spin energy")
    return float(energy)
