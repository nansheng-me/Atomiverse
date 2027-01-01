#!/usr/bin/env python3
"""Independent product-basis reference for the four-spin susceptibility."""

import json

import numpy as np


def _embed(operator, site):
    """Place a two-state operator on one of four sites, leftmost bit first."""
    return np.kron(np.kron(np.eye(2**site), operator), np.eye(2 ** (3 - site)))


_z = [_embed(np.diag([0.5, -0.5]), i) for i in range(4)]
_plus = [_embed([[0.0, 1.0], [0.0, 0.0]], i) for i in range(4)]
_bonds = [_z[i] @ _z[i + 1] + (_plus[i] @ _plus[i + 1].T + _plus[i].T @ _plus[i + 1]) / 2 for i in range(3)]
_m = np.array([2 - state.bit_count() for state in range(16)])
_sectors = {m: np.flatnonzero(_m == m) for m in range(-2, 3)}


def reference(link, temperature):
    """Return sector eigenvalues and Jχ from all 16 states at the given T/J."""
    h = _bonds[0] + _bonds[2] + link * _bonds[1]
    levels = {m: np.linalg.eigvalsh(h[np.ix_(indices, indices)]) for m, indices in _sectors.items()}
    energy = np.concatenate(list(levels.values()))
    magnetization = np.repeat(list(levels), [len(block) for block in levels.values()])
    t = np.asarray(temperature, dtype=np.float64)
    weights = np.exp((energy.min() - energy) / t[..., None])
    partition = weights.sum(axis=-1)
    mean = (weights @ magnetization) / partition
    mean_square = (weights @ magnetization**2) / partition
    return levels, (mean_square - mean**2) / t


if __name__ == "__main__":
    temperatures = [0.025, 0.05, 0.1, 0.2, 0.25]
    rows = []
    for k in (0.0, 0.05, 0.1):
        spectrum, chi = reference(k, temperatures)
        rows.append(
            {
                "K/J": k,
                "E/J_by_M": {m: values.tolist() for m, values in spectrum.items()},
                "J_chi": chi.tolist(),
            }
        )
    print(json.dumps({"J": 1, "T/J": temperatures, "results": rows}, allow_nan=False))
