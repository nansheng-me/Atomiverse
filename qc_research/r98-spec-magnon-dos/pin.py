"""Independent real-space, closed-walk and continuum pins in units of JS."""

import json
from math import acos, comb, cos, pi

import numpy as np
from scipy.integrate import quad


def dense_spectrum() -> np.ndarray:
    """Diagonalize the bond Laplacian of the 6 by 6 periodic honeycomb."""
    cells = np.arange(36).reshape(6, 6)
    laplacian = np.zeros((72, 72))
    for i, j in np.ndindex(cells.shape):
        a = cells[i, j]
        for b in (cells[i, j], cells[(i + 1) % 6, j], cells[i, (j + 1) % 6]):
            b_site = b + cells.size
            laplacian[a, a] += 1
            laplacian[b_site, b_site] += 1
            laplacian[a, b_site] -= 1
            laplacian[b_site, a] -= 1
    return np.linalg.eigvalsh(laplacian)


# Per-site closed walks of lengths 0 through 4. A four-step return either
# revisits the origin at step two or retraces a two-bond path.
WALKS = (1, 0, 3, 0, 3 * 3 + 3 * 2)
MOMENTS = [sum(comb(p, k) * 3 ** (p - k) * (-1) ** k * WALKS[k] for k in range(p + 1)) for p in range(5)]


def radial_cdf(r: float) -> float:
    """Probability that the resultant of three independent unit phasors has length <= r."""
    if r <= 0:
        return 0.0
    if r >= 3:
        return 1.0

    def integrand(t):
        s = 2 * cos(t)
        if t == pi / 2:
            return (2 / pi) * (r >= 1)
        threshold = (s * s + 1 - r * r) / (2 * s)
        return 2 * acos(min(1, max(-1, threshold))) / pi**2

    points = [acos(s / 2) for s in (abs(1 - r), 1 + r) if 0 < s < 2]
    value, error = quad(integrand, 0, pi / 2, points=points, epsabs=1e-12, epsrel=1e-12)
    if not error < 2e-12:
        raise ArithmeticError(f"quadrature error {error} at radius {r}")
    return value


def continuum_masses() -> np.ndarray:
    """Difference the energy CDF at 32 edges using reflection about x = 3."""
    lower = np.array([(1 - radial_cdf(3 - 6 * i / 31)) / 2 for i in range(16)])
    return np.diff(np.concatenate((lower, 1 - lower[::-1])))


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "spectrum": dense_spectrum().tolist(),
                "raw_moments": MOMENTS,
                "fourth_about_three": WALKS[4],
                "bin_masses": continuum_masses().tolist(),
            },
            allow_nan=False,
        )
    )
