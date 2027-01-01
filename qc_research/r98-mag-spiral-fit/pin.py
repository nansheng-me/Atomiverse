"""Independent periodic spin chains and dense cosine fits for the three-shell pin."""

import json

import numpy as np


def reference(n):
    """Return bond energies, design ranks and identifiable coefficients at N >= 3."""
    length = 3 * n
    if length <= 6:
        raise ValueError("The chain must exceed twice the third-shell distance")
    q = 2 * np.pi * np.arange(n) / n
    angles = q[:, None] * np.arange(length)
    spins = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    shells = np.arange(1, 4)
    bonds = np.column_stack(
        [np.ones(n)] + [-np.einsum("mij,mij->m", spins, np.roll(spins, -r, axis=1)) / length for r in shells]
    )
    energies = bonds @ np.array([1.25, 2.0, -0.75, 0.5])

    design = np.column_stack((np.ones(n), -np.cos(q[:, None] * shells)))
    fit, _, full_rank, _ = np.linalg.lstsq(design, energies, rcond=1e-12)
    rank = full_rank
    if full_rank < design.shape[1]:
        # The full minimum-norm solution cannot distinguish aliased shells.
        design = design[:, : n // 2 + 1]
        fit, _, rank, _ = np.linalg.lstsq(design, energies, rcond=1e-12)
    if rank != design.shape[1]:
        raise ValueError("The reduced cosine design is still rank deficient")
    return {
        "n": n,
        "energies": energies.tolist(),
        "full_rank": int(full_rank),
        "fit_rank": int(rank),
        "fit": fit.tolist(),
        "max_residual": float(np.max(np.abs(design @ fit - energies))),
    }


if __name__ == "__main__":
    for size in (8, 7, 6, 5, 4, 3):
        print(json.dumps(reference(size), allow_nan=False))
