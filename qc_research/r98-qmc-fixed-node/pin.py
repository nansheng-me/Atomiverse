"""Independent Hermite and sine-basis pins for the right oscillator pocket."""

import numpy as np
from scipy.linalg import eigh
from scipy.special import hermite


def sine_energy(wall: float, modes: int, length: float = 8.0) -> float:
    """Lowest Ritz energy on (wall, wall + length) in oscillator units."""
    k = np.arange(1, modes + 1)
    r = np.arange(1, 2 * modes + 1)
    parity = (-1.0) ** r
    # Cosine moments of (wall + y)^2 / 2, divided by the interval length.
    moments = np.empty(2 * modes + 1)
    moments[0] = wall**2 / 2 + wall * length / 2 + length**2 / 6
    moments[1:] = (wall * length * (parity - 1) + length**2 * parity) / (np.pi * r) ** 2
    matrix = np.diag((np.pi * k / length) ** 2 / 2)
    matrix += moments[abs(k[:, None] - k)]
    matrix -= moments[k[:, None] + k]
    return float(eigh(matrix, subset_by_index=(0, 0), eigvals_only=True)[0])


if __name__ == "__main__":
    for n in (1, 2):
        a = float(hermite(n).roots.max())
        for m in (64, 128):
            energy = sine_energy(a, m)
            print(n, a, n + 0.5, m, energy)
            assert abs(energy - (n + 0.5)) < 1e-9
