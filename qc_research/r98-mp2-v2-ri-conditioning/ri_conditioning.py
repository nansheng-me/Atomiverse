"""Real closed-shell RI-MP2 with an absolute auxiliary metric cutoff."""

import numpy as np


def ri_factors(metric, rows, cutoff):
    """Whiten (ia, P) rows in Ha against a PSD metric in Ha, returning (ia, rank) in sqrt(Ha)."""
    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("expected a finite nonnegative cutoff in Ha")
    left, values, _ = np.linalg.svd(metric, full_matrices=False, hermitian=False)
    keep = values > cutoff
    factors = rows @ left[:, keep]
    factors /= np.sqrt(values[keep])
    return np.ascontiguousarray(factors)


def correlation_energy(factors, occupied, virtual):
    """Return canonical MP2 correlation in Ha from real factors and orbital energies in Ha."""
    blocks = factors.reshape(len(occupied), len(virtual), factors.shape[1])
    virtual_sums = np.add.outer(virtual, virtual)
    energy = 0.0
    for i, ei in enumerate(occupied):
        for j in range(i, len(occupied)):
            direct = blocks[i] @ blocks[j].T
            denominator = (ei + occupied[j]) - virtual_sums
            pair = np.sum(direct * (2 * direct - direct.T) / denominator)
            energy += pair if i == j else 2 * pair
    return float(energy)
