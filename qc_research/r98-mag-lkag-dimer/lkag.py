"""Collinear LKAG residues for a frozen, noninteracting spin dimer."""

import numpy as np


def curvatures(eps1, eps2, b1, b2, t, fillings=(1, 2)):
    """Return K in eV/rad² for each requested spinor count (1 or 2).

    Fillings may mix Python and NumPy integers in any order.
    Energies in eV are promoted to float64 before forming the spin blocks.
    The splitting at site i is 2 b_i.
    A closed or numerically unresolved Fermi gap raises ValueError.
    """
    # Preserve scalar types until validation. NumPy promotes mixed uint64 and int to float64.
    if not isinstance(fillings, np.ndarray):
        fillings = np.asarray(fillings, dtype=object)
    if (
        fillings.ndim != 1
        or not fillings.size
        or not all(
            isinstance(n, (int, np.integer)) and not isinstance(n, (bool, np.timedelta64)) and n in (1, 2)
            for n in fillings
        )
    ):
        raise ValueError("fillings must be a sequence of spinor counts 1 or 2")
    counts = np.asarray(fillings, dtype=np.intp)
    eps1, eps2, b1, b2, t = map(float, (eps1, eps2, b1, b2, t))
    blocks = np.array(
        [
            [[eps1 - b1, -t], [-t, eps2 - b2]],
            [[eps1 + b1, -t], [-t, eps2 + b2]],
        ]
    )
    levels, vectors = np.linalg.eigh(blocks)
    ordered = np.sort(levels, axis=None)
    gap = ordered[counts] - ordered[counts - 1]
    if not np.all(gap > 8 * np.finfo(float).eps * np.max(np.abs(ordered))):
        raise ValueError("closed or unresolved Fermi gap")

    # Occupy through the highest occupied level across both spin channels.
    occupied = (levels <= ordered[counts - 1, None, None]).astype(int)
    delta_f = occupied[:, 0, :, None] - occupied[:, 1, None, :]
    delta_e = levels[0, :, None] - levels[1, None, :]
    # Equal occupations cancel even if both poles coincide.
    weights = np.divide(delta_f, delta_e, out=np.zeros_like(delta_f, dtype=float), where=delta_f != 0)
    p12 = vectors[0, 0] * vectors[0, 1]
    p21 = vectors[1, 1] * vectors[1, 0]
    residues = (weights * np.outer(p12, p21)).sum(axis=(1, 2))
    return -2 * b1 * b2 * residues
