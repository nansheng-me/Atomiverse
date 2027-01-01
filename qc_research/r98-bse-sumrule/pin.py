"""All-root reference for a four-transition singlet in atomic units."""

import json
from importlib.metadata import version

import numpy as np
from fixtures.bse.bse import solve

EPS = np.array([0, 1 / 2, 1 / 2, 7 / 8, 7 / 8])
K = np.kron([[2, 1], [1, 1]], np.ones((2, 2))) / 32
SPATIAL = np.array([[1 / 2, 0, 0]] * 2 + [[1 / 4, 1 / 4, 1 / 4]] * 2)
DIPOLES = np.sqrt(2) * SPATIAL


def singlet():
    """Supply the fixture with all pair symmetries of (0a|0b)."""
    eri = np.zeros((EPS.size,) * 4)
    eri[0, 1:, 0, 1:] = eri[1:, 0, 0, 1:] = K
    eri[0, 1:, 1:, 0] = eri[1:, 0, 1:, 0] = K
    return solve(EPS, eri, 1)


def residues(energies, vectors, dipoles):
    """Return the dipole weights and length-gauge strengths for every root."""
    weights = np.sum((vectors.T @ dipoles) ** 2, axis=1)
    return np.stack((weights, (2 / 3) * energies * weights))


def pole_moments(poles, weights):
    """Sum M0 through M4 directly over the complete spectrum."""
    return [float(weights @ poles**k) for k in range(5)]


if __name__ == "__main__":
    model = singlet()
    poles = model["singlet"]
    weights, strengths = residues(poles, model["singlet_vectors"], DIPOLES)
    record = {
        "versions": {name: version(name) for name in ("numpy", "scipy", "pyscf")},
        "nocc": 1,
        "eps_Ha": EPS.tolist(),
        "K_Ha": K.tolist(),
        "spatial_bohr": SPATIAL.tolist(),
        "poles_Ha": poles.tolist(),
        "weights": weights.tolist(),
        "strengths": strengths.tolist(),
        "moments": pole_moments(poles, weights),
        "sum_weights": float(weights.sum()),
        "sum_f": float(strengths.sum()),
    }
    print(json.dumps(record, allow_nan=False))
