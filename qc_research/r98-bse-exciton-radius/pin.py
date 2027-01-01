#!/usr/bin/env python3
"""Independent full electron–hole pair reference for a periodic TDA state."""

import json
from itertools import product

import numpy as np
from scipy.linalg import dft

SHAPE = (5, 4)
SPACING = (2.0, 3.0)
ATOL = 1e-12


def states():
    """Return the Fourier sum of the three prescribed amplitudes and its controls."""
    nx, ny = SHAPE
    kx, ky = np.indices(SHAPE)
    coefficients = sum(
        weight * np.exp(-2j * np.pi * (x * kx / nx + y * ky / ny))
        for x, y, weight in [(0, 0, 1), (4, 1, 2j), (2, 2, -3)]
    ) / np.sqrt(14 * nx * ny)
    unity = np.ones(SHAPE, dtype=complex)
    theta_c = 0.17 * kx**2 + 0.31 * ky
    theta_v = 0.23 * kx * ky - 0.19 * ky**2
    return {
        "base": (coefficients, unity, unity),
        "compensated": (
            coefficients * np.exp(1j * (theta_v - theta_c)),
            np.exp(1j * theta_c),
            np.exp(1j * theta_v),
        ),
        "global": (coefficients * np.exp(0.73j), unity, unity),
        "scaled": ((2 + 3j) * coefficients, unity, unity),
        "translated": (coefficients * np.exp(-2j * np.pi * ky / ny), unity, unity),
    }


def dense_pair(coefficients, conduction, valence, spacing):
    """Sum the full pair density by displacement and enumerate nearby images."""
    nx, ny = coefficients.shape
    u = np.kron(dft(nx, scale="sqrtn"), dft(ny, scale="sqrtn")).conj()
    pair = (u * (conduction * coefficients * valence.conj()).ravel()) @ u.conj().T
    x, y = np.indices((nx, ny)).reshape(2, -1)
    dx = (x[:, None] - x) % nx
    dy = (y[:, None] - y) % ny
    mass = np.bincount((dx * ny + dy).ravel(), weights=np.abs(pair.ravel()) ** 2)
    norm = mass.sum()
    probability = mass.reshape(nx, ny) / norm
    ax, ay = map(np.float64, spacing)
    distance2 = np.minimum.reduce(
        [((x + i * nx) * ax) ** 2 + ((y + j * ny) * ay) ** 2 for i, j in product((-1, 0, 1), repeat=2)]
    )
    moment = probability.ravel() @ distance2
    return norm, probability, moment, np.sqrt(moment)


def checked_reference(name, inputs):
    """Verify the dense pin against the analytic three-site distribution."""
    norm, probability, moment, radius = dense_pair(*inputs, SPACING)
    expected = np.zeros(SHAPE)
    expected[[0, 4, 2], [0, 1, 2]] = np.array([1, 4, 9]) / 14
    if name == "translated":
        expected = np.roll(expected, 1, axis=1)
    expected_moment = (197 if name == "translated" else 260) / 7
    np.testing.assert_allclose(probability, expected, rtol=0, atol=ATOL)
    np.testing.assert_allclose(
        [norm, probability.sum(), moment, radius],
        [13 if name == "scaled" else 1, 1, expected_moment, np.sqrt(expected_moment)],
        rtol=0,
        atol=ATOL,
    )
    return norm, probability, moment, radius


if __name__ == "__main__":
    cases = {}
    for name, inputs in states().items():
        norm, probability, moment, radius = checked_reference(name, inputs)
        cases[name] = {
            "inputs_real_imag": {
                key: np.stack((z.real, z.imag), axis=-1).tolist()
                for key, z in zip(("A", "c", "v"), inputs, strict=True)
            },
            "norm": norm,
            "probability": probability.tolist(),
            "moment_bohr2": moment,
            "rms_bohr": radius,
        }
    print(json.dumps({"shape": SHAPE, "spacing_bohr": SPACING, "cases": cases}, allow_nan=False))
