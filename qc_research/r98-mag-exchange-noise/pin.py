#!/usr/bin/env python3
"""Independent four-parameter fits for a noisy ordered spin bond."""

import json
from itertools import product

import numpy as np

SEED = 98
REPEATS = 16_384
SIGNS = list(product((1, -1), repeat=2))
DESIGN = np.array([(1, s, t, s * t) for s, t in SIGNS], dtype=float)
AXES = np.eye(3)
CROSSES = np.cross(AXES[:, None], AXES[None, :]).reshape(9, 3)


def noise_factor():
    """Columns are responses of the raw energies to independent unit noises (meV)."""
    loading = np.kron([1, 2, -1, -2, 1, 3, 1, -3, 2], [1, -0.5, 0.25, 0])
    return np.column_stack((0.2 * np.eye(36), np.full(36, 0.3), 0.4 * loading))


def fit(energies):
    """Fit c, h, k and J per quartet for each row, then project onto axial vectors."""
    coefficients = np.linalg.solve(DESIGN, energies.reshape(-1, 4).T)
    exchange = coefficients[3].reshape(-1, 9)
    return np.column_stack((exchange, 0.5 * (exchange @ CROSSES)))


def reference():
    """Return exact response and simulated sample covariances in meV squared."""
    factor = noise_factor()
    response = fit(factor.T).T
    exchange = np.array([[4, -2, 3], [1, 5, -1], [-3, 2, 6]])
    scale = np.arange(1, 10)
    coefficients = np.column_stack((2 * scale, -0.3 * scale, 0.1 * scale, exchange.ravel()))
    baseline = (coefficients @ DESIGN.T).ravel()

    rng = np.random.Generator(np.random.PCG64(SEED))
    fitted = np.empty((REPEATS, 12))
    for start in range(0, REPEATS, 1024):
        rows = fitted[start : start + 1024]
        draws = rng.standard_normal((len(rows), factor.shape[1]))
        rows[:] = fit(baseline + draws @ factor.T)
    return response @ response.T, np.cov(fitted, rowvar=False, ddof=1)


if __name__ == "__main__":
    exact, sample = reference()
    pairs = [a + b for a, b in product("xyz", repeat=2)]
    print(
        json.dumps(
            {
                "seed": SEED,
                "repeats": REPEATS,
                "units": "meV^2",
                "pairs": pairs,
                "quartet": SIGNS,
                "outputs": [f"J_{pair}" for pair in pairs] + ["D_x", "D_y", "D_z"],
                "exact": exact.tolist(),
                "sample": sample.tolist(),
            },
            allow_nan=False,
        )
    )
