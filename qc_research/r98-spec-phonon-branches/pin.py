"""Closed-form reference for the three-coordinate phonon crossing."""

import json
from math import atan2, cos, hypot, sin

import numpy as np

A = np.array([1, 2, 2]) / 3
B = np.array([2, 1, -2]) / 3
C = np.array([-2, 2, -1]) / 3


def reference(t):
    """Return squared frequencies, transported mass-weighted modes and spectral projectors."""
    gap = hypot(5 - t, 2 * t)
    angle = atan2(2 * t, 5 - t) / 2
    values = np.array([(13 + t - gap) / 2, 4 - t, (13 + t + gap) / 2])
    low = A * cos(angle) - C * sin(angle)
    high = A * sin(angle) + C * cos(angle)
    modes = np.column_stack((low, B, high))
    if t == 0:
        spectator = np.outer(C, C)
        projectors = np.stack((np.eye(3) - spectator, spectator))
    else:
        projectors = np.stack([np.outer(v, v) for v in modes.T])
    return values, modes, projectors


if __name__ == "__main__":
    grids = {}
    for size in (5, 9):
        points = []
        for t in np.linspace(-1, 1, size):
            values, modes, projectors = reference(t)
            points.append(
                {
                    "t": float(t),
                    "lambda": values.tolist(),
                    "omega": np.sqrt(values).tolist(),
                    "weighted_columns": modes.tolist(),
                    "projectors": projectors.tolist(),
                }
            )
        grids[size] = points
    print(
        json.dumps(
            {"convention": "A,b,C in incoming phases, joint A,b projector at zero", "grids": grids}, allow_nan=False
        )
    )
