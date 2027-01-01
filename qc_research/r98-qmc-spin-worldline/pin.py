"""Exact finite-slice and continuous-time pins for a transverse Ising dimer."""

import json
from itertools import product
from math import cosh, factorial, hypot, sinh, tanh
from operator import index

import numpy as np

BETA, J, GAMMA = 1.25, 0.7, 0.8


def continuum(beta=BETA, j=J, gamma=GAMMA):
    """Partition function and first two field-insertion cumulants from the four energy levels."""
    beta, j, gamma = map(float, (beta, j, gamma))
    radius = hypot(j, 2 * gamma)
    half_z = cosh(beta * j) + cosh(beta * radius)
    if gamma == 0:
        return {"Z": 2 * half_z, "mean": 0.0, "variance": 0.0}

    q = 4 * gamma**2 / radius
    slope = beta * sinh(beta * radius) / half_z
    mean = q * slope
    variance = (2 * q - q**2 / radius) * slope + (beta * q) ** 2 * cosh(beta * radius) / half_z - mean**2
    return {"Z": 2 * half_z, "mean": mean, "variance": variance}


def finite(m, beta=BETA, j=J, gamma=GAMMA):
    """Trace one Taylor block power for periodic kink moments and the field response."""
    m = index(m)
    if m < 1:
        raise ValueError("A closed path needs at least one slice")
    beta, j, gamma = map(float, (beta, j, gamma))
    delta = beta / m
    x = delta * gamma
    states = np.array(list(product((-1, 1), repeat=2)))
    distance = np.count_nonzero(states[:, None] != states[None, :], axis=-1)
    weights = np.exp(0.5 * delta * j * states.prod(axis=1))
    transfer = np.outer(weights, weights) * cosh(x) ** (2 - distance) * sinh(x) ** distance

    # Superdiagonal r contains the coefficient of t**r in T * exp(t * distance).
    blocks = np.zeros((20, 20), dtype=np.float64)
    view = blocks.reshape(5, 4, 5, 4)
    for r in range(5):
        coefficient = transfer * distance**r / factorial(r)
        for i in range(5 - r):
            view[i, :, i + r, :] = coefficient

    top = np.linalg.matrix_power(blocks, m)[:4].reshape(4, 5, 4)
    traces = np.trace(top, axis1=0, axis2=2)
    z = traces[0]
    mean, second, third, fourth = (factorial(r) * traces[r] / z for r in range(1, 5))
    variance = second - mean**2
    central4 = fourth - 4 * mean * third + 6 * mean**2 * second - 3 * mean**4
    response = 2 * m * x * tanh(x) + (2 * x / sinh(2 * x) if x else 1.0) * mean
    return {"M": m, "Z": z, "mean": mean, "variance": variance, "C4": central4, "Q": response}


if __name__ == "__main__":
    exact = continuum()
    rows = []
    for slices in (4, 8, 16, 32, 64):
        row = finite(slices)
        row["mean_error"] = row["mean"] - exact["mean"]
        row["variance_error"] = row["variance"] - exact["variance"]
        row["Q_error"] = row["Q"] - exact["mean"]
        rows.append(row)
    print(json.dumps({"beta": BETA, "J": J, "gamma": GAMMA, "continuum": exact, "finite": rows}, indent=2))
