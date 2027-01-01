#!/usr/bin/env python3
"""Exact paired-subset reference for small QMC block samples."""

import json
from fractions import Fraction
from itertools import combinations
from numbers import Integral
from statistics import mean, variance


def _fraction(value):
    # Fraction can retain fixed-width integer scalars in its numerator.
    if isinstance(value, Integral):
        return Fraction(int(value))
    if hasattr(value, "as_integer_ratio"):
        return Fraction(*value.as_integer_ratio())
    return Fraction(value)


def reference(x, y):
    """Return rational moments and variances or identify an unsafe subset."""
    x, y = tuple(map(_fraction, x)), tuple(map(_fraction, y))
    n = len(x)
    pairs = tuple(zip(x, y, strict=True))
    total_y = sum(y)
    if 10**12 * abs(total_y) <= sum(map(abs, y)):
        return {"refuse": "full sample"}

    ratio = sum(x) / total_y

    pseudovalues = []
    for indices in combinations(range(n), n - 1):
        retained_x, retained_y = zip(*(pairs[i] for i in indices), strict=True)
        denom = sum(retained_y)
        if 10**12 * abs(denom) <= sum(map(abs, retained_y)):
            omitted = sum(range(n)) - sum(indices)
            return {"refuse": f"deleted index {omitted}"}
        pseudovalues.append(n * ratio - (n - 1) * sum(retained_x) / denom)

    mx, my = mean(x), mean(y)
    vx, vy = variance(x), variance(y)
    cov = sum((a - mx) * (b - my) for a, b in pairs) / (n - 1)
    diagonal = vx + ratio**2 * vy
    return {
        "ratio": ratio,
        "var_x": vx,
        "var_y": vy,
        "cov_xy": cov,
        "linear_variance": (diagonal - 2 * ratio * cov) / (n * my**2),
        "without_covariance": diagonal / (n * my**2),
        "jackknife_variance": variance(pseudovalues) / n,
    }


if __name__ == "__main__":
    x = (2, 4, 5, 9)
    y = (1, 2, 3, 4)
    pins = {
        "paired": reference(x, y),
        "reversed": reference(x, y[::-1]),
        "proportional": reference((2, 4, 6, 8), y),
        "above_guard": reference((1, 2, 3), (2, 1, -1 + 2**-36)),
        "dominant": reference((2**60, 3, 5), (2**60, 1, 1)),
    }
    for label, delta in (("zero", 0), ("near", 2**-44)):
        pins[f"full_{label}"] = reference((1, 2, 3), (1, -1, delta))
        pins[f"deletion_{label}"] = reference((1, 2, 3), (2, 1, -1 + delta))
    print(json.dumps(pins, default=str, sort_keys=True))
