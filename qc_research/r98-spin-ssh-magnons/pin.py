#!/usr/bin/env python3
"""Generate small-chain reference spectra in the full spin product basis."""

import json

import numpy as np

SZ = np.diag([0.5, -0.5])
RAISE = np.array([[0.0, 1.0], [0.0, 0.0]])
PAIR = np.kron(SZ, SZ) + 0.5 * (np.kron(RAISE, RAISE.T) + np.kron(RAISE.T, RAISE))


def finite_spin_block(bonds):
    """Return the all-up energy, site-ordered one-flip block and excitation energies."""
    n = len(bonds) + 1
    h = np.zeros((2**n, 2**n))
    for i, exchange in enumerate(bonds):
        left = np.eye(2**i)
        right = np.eye(2 ** (n - i - 2))
        h -= exchange * np.kron(np.kron(left, PAIR), right)

    # Site zero is the most significant bit. A set bit denotes a down spin.
    flips = 2 ** np.arange(n - 1, -1, -1)
    outside = np.ones(2**n, dtype=bool)
    outside[flips] = False
    if np.any(h[np.ix_(outside, flips)]):
        raise ValueError("One-flip states couple to other spin sectors")
    ground = h[0, 0]
    block = h[np.ix_(flips, flips)] - ground * np.eye(n)
    return ground, block, np.linalg.eigvalsh(block)


def main():
    """Print the reference data for each open chain as a JSON array."""
    records = []
    for bonds in (
        (1.0,),
        (0.5, 1.5, 0.5, 1.5, 0.5),
        (1.5, 0.5, 1.5, 0.5, 1.5),
        (0.5, 1.5, 0.5, 1.5),
    ):
        ground, block, energies = finite_spin_block(bonds)
        record = {
            "bonds": bonds,
            "E_F": ground,
            "block": block.tolist(),
            "energies": energies.tolist(),
        }
        records.append(record)
    print(json.dumps(records, allow_nan=False))


if __name__ == "__main__":
    main()
