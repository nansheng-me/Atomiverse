"""Real closed-shell MP2 correlation in a selected canonical orbital space."""

import numpy as np

ENERGY_100 = (-173, -82, -51, 9, 23, 48, 91)
A = ((2, -1, 4, 3), (5, 2, -3, 1), (-2, 4, 1, -5))
B = ((1, 3, -2, 4), (3, -1, 5, 2), (4, 2, -4, 1))


def integrals():
    """Dense float64 (ia|jb) in Hartree in the original orbital order."""
    factors = np.stack((A, B), axis=-1).astype(np.float64)
    pairs = factors.reshape(-1, 2)
    return (pairs @ pairs.T / 1000).reshape(factors.shape[:2] * 2)


def correlation(energies, ovov, labels, occupied, virtual):
    """Return opposite- and same-spin energies (Ha) for the requested labels.

    Energies and labels follow storage order, occupied block first. The four
    axes of ovov follow those same blocks. Both inputs use Hartree.
    Supply a one-dimensional sequence with one unique label per orbital.
    Each active selection must be a one-dimensional sequence of distinct
    labels from its own block.
    Invalid storage labels or active selections raise ValueError.
    """
    nocc, nvir = ovov.shape[:2]
    labels = np.asarray(labels)
    if labels.shape != (nocc + nvir,) or np.unique(labels).size != labels.size:
        raise ValueError("Provide one-dimensional storage labels with one unique label per orbital")
    occupied = np.asarray(occupied)
    virtual = np.asarray(virtual)
    if occupied.ndim != 1 or virtual.ndim != 1:
        raise ValueError("Provide one-dimensional occupied and virtual selections")
    occ = np.flatnonzero(np.isin(labels[:nocc], occupied))
    vir = np.flatnonzero(np.isin(labels[nocc:], virtual))
    if occ.size != occupied.size or vir.size != virtual.size:
        raise ValueError("Select distinct labels from each matching orbital block")
    active = ovov[np.ix_(occ, vir, occ, vir)]
    gap = energies[occ, None] - energies[nocc + vir]
    opposite = same = 0.0
    for i, direct in enumerate(active):
        # Both arrays have axes (a, j, b). Exchange is a view with a and b swapped.
        amplitude = direct / (gap[i, :, None, None] + gap)
        pair = np.einsum("ajb,ajb->", amplitude, direct)
        opposite += pair
        same += pair - np.einsum("ajb,ajb->", amplitude, direct.swapaxes(0, 2))
    return float(opposite), float(same)
