"""Independent finite-window reference by adaptive density quadrature."""

import json
import math
import warnings
from itertools import pairwise
from statistics import NormalDist

from scipy.integrate import IntegrationWarning, quad

ATOL = RTOL = 2e-12


def integrate(profile, center, width, strength, lower, upper):
    """Return the area and summed absolute error estimate for a pin window."""
    if profile == "gaussian":
        pdf = NormalDist(center, width).pdf

        def density(x):
            return strength * pdf(x)

    elif profile == "lorentzian":

        def density(x):
            return strength * width / (math.pi * ((x - center) ** 2 + width**2))

    else:
        raise ValueError(f"unknown profile {profile!r}")

    edges = (lower, center, upper) if lower < center < upper else (lower, upper)
    area = error = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        for a, b in pairwise(edges):
            value, estimate = quad(density, a, b, epsabs=1e-13, epsrel=1e-13)
            area += value
            error += estimate
    if not math.isfinite(area) or not math.isfinite(error) or error > 1e-12:
        raise ArithmeticError(f"unreliable quadrature: {area=} {error=}")
    return area, error


def pins():
    """Yield one JSON-compatible reference record per profile and window."""
    for profile in ("gaussian", "lorentzian"):
        for center, width, strength, lower, upper in (
            (3.0, 0.5, 2.0, 2.5, 3.5),
            (3.0, 0.5, 2.0, 2.75, 4.0),
            (3.0, 0.5, 2.0, 3.0, 3.5),
            (3.0, 0.5, 2.0, 4.0, 5.0),
            (-1.0, 0.25, 0.7, -1.75, -1.1),
            (3.0, 0.5, 2.0, 3.25, 3.25),
        ):
            inputs = {
                "profile": profile,
                "center": center,
                "width": width,
                "strength": strength,
                "lower": lower,
                "upper": upper,
            }
            reference, error = integrate(**inputs)
            yield {"inputs": inputs, "reference": reference, "error": error, "atol": ATOL, "rtol": RTOL}


if __name__ == "__main__":
    for record in pins():
        print(json.dumps(record, allow_nan=False))
