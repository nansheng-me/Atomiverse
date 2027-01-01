"""Independent dense and singlet/triplet reference for the Heisenberg dimer."""

import json
import platform
from math import exp

import numpy as np
import scipy
from scipy.stats import poisson

CASES = ((1, 1, 26), (2, 2, 26), (2, 2, 6))


def hamiltonian(j):
    """Physical spin Hamiltonian in lexicographic up/down product order."""
    matrix = np.diag([1.0, -1.0, -1.0, 1.0]) * (j / 4)
    matrix[1, 2] = matrix[2, 1] = j / 2
    return matrix


def reference(j, beta, cutoff):
    """Pin the thermal energy and order statistics through the inclusive cutoff."""
    levels = np.linalg.eigvalsh(hamiltonian(j))
    weights = np.exp(-beta * (levels - levels.min()))
    energy = (weights @ levels) / weights.sum()
    x = beta * j
    singlet = 1 / (1 + 3 * exp(-x))
    np.testing.assert_allclose(levels, np.array([-3, 1, 1, 1]) * j / 4, atol=2e-14, rtol=0)
    np.testing.assert_allclose(energy, j / 4 - j * singlet, atol=2e-14, rtol=0)

    orders = np.arange(cutoff + 1)
    tail = singlet * poisson.sf(cutoff, x)
    probabilities = singlet * poisson.pmf(orders, x)
    probabilities[0] += 1 - singlet
    probabilities /= 1 - tail
    mean = probabilities @ orders
    # n P(n) = x P(n-1) keeps the missing moment visible below one energy ulp.
    bias = j * singlet * (poisson.sf(cutoff - 1, x) - tail) / (1 - tail)
    return {
        "j": j,
        "beta": beta,
        "cutoff": cutoff,
        "spectrum": levels.tolist(),
        "energy": energy,
        "probabilities": probabilities.tolist(),
        "mean": mean,
        "variance": probabilities @ (orders - mean) ** 2,
        "finite_energy": j / 4 - mean / beta,
        "tail": tail,
        "bias": bias,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "cases": [reference(*case) for case in CASES],
            },
            allow_nan=False,
        )
    )
