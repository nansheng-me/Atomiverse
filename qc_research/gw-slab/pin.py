"""Offline real-space energy pins for neutral pairs of Gaussian sheets."""

import json
import math
import warnings

from fixtures.slab.slab import closed_form, real_energy
from scipy.integrate import IntegrationWarning, quad

ATOL = 2e-15  # Ha/bohr²
HEIGHTS = (12, 16, 20, 24, 32, 48, 64, 96)
CASES = ((4.0, 0.5, 0.01, HEIGHTS), (3.0, 0.35, 0.04, tuple(h for h in HEIGHTS if h >= 24)))


def finite_energy(height, d, width, sigma):
    """Return half-cell energy per area (Ha/bohr²) from wrapped pair distances."""
    scale = math.sqrt(2) * width
    limit = 12
    half = height / 2

    def integrand(t):
        x = scale * t
        cross = abs(math.remainder(x + d, height))
        same = abs(math.remainder(x, height))
        return (cross - same) * math.exp(-0.5 * t * t) / math.sqrt(2 * math.pi)

    # Both distances change slope at integer multiples of half the cell height.
    points = []
    for shift in (0.0, d):
        first = math.floor((shift - limit * scale) / half) + 1
        stop = math.ceil((shift + limit * scale) / half)
        points.extend((k * half - shift) / scale for k in range(first, stop))

    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        mean, error = quad(integrand, -limit, limit, points=points, epsabs=1e-13, epsrel=1e-13)

    factor = 2 * math.pi * sigma**2
    energy = factor * mean
    tail = half * math.erfc(limit / math.sqrt(2))
    uncertainty = factor * (error + tail)
    if not math.isfinite(energy) or not math.isfinite(uncertainty) or uncertainty > ATOL:
        raise ArithmeticError(f"Unresolved real-space energy at height {height} bohr")
    return energy


if __name__ == "__main__":
    warnings.simplefilter("error", IntegrationWarning)
    for d, width, sigma, heights in CASES:
        isolated = real_energy(d, width, sigma)
        analytic = closed_form(d, width, sigma)
        if not math.isclose(isolated, analytic, rel_tol=0, abs_tol=ATOL):
            raise ArithmeticError("Isolated field integral disagrees with its analytic energy")
        for height in heights:
            record = {
                "d_bohr": d,
                "width_bohr": width,
                "sigma_e_bohr2": sigma,
                "height_bohr": height,
                "field_Ha_bohr2": isolated,
                "analytic_Ha_bohr2": analytic,
                "half_cell_Ha_bohr2": finite_energy(height, d, width, sigma),
            }
            print(json.dumps(record, allow_nan=False, sort_keys=True))
