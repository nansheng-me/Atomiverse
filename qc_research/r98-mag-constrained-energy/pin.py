#!/usr/bin/env python3
"""Closed-form energies and derivatives for the two-moment scan."""

import json
from math import cos, sin


def reference(theta, scale):
    """Return energy, slope and curvature in model units and radians."""
    energy = -1.5 * cos(theta)
    slope = 1.5 * sin(theta)
    curvature = -energy
    penalty = scale * (3 * theta**2 / 8 - 5 * theta / 16 + 9 / 128)
    penalty_slope = scale * (3 * theta / 4 - 5 / 16)
    penalty_curvature = 3 * scale / 4
    return {
        "theta": theta,
        "scale": scale,
        "physical": (energy, slope, curvature),
        "penalty": (penalty, penalty_slope, penalty_curvature),
        "total": (energy + penalty, slope + penalty_slope, curvature + penalty_curvature),
    }


if __name__ == "__main__":
    for angle in (-1, -0.5, 0, 0.5, 1):
        for strength in (1, 3):
            print(json.dumps(reference(angle, strength), allow_nan=False))
