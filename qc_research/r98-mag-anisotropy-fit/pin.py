"""Exact synthetic anisotropy reference from spectral projections and polarization."""

import json
from fractions import Fraction
from math import sumprod

# Integer numerators of the principal axes, each with denominator three.
AXES = ((1, 2, 2), (2, 1, -2), (-2, 2, -1))
SPECTRUM = (-4, 1, 3)
DIRECTIONS = (
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 1, 0),
    (1, -1, 0),
    (1, 0, 1),
    (1, 0, -1),
    (0, 1, 1),
    (0, 1, -1),
)
HELD_OUT = (1, 1, 1)


def energy(direction):
    """Evaluate the spectral model in meV along a nonzero integer vector."""
    numerator = sum(value * sumprod(axis, direction) ** 2 for value, axis in zip(SPECTRUM, AXES, strict=True))
    return 7 + Fraction(numerator, 9 * sumprod(direction, direction))


if __name__ == "__main__":
    for i, axis in enumerate(AXES):
        for j, other in enumerate(AXES):
            assert sumprod(axis, other) == 9 * (i == j)

    energies = [energy(d) for d in DIRECTIONS]
    offset = sum(energies[:3]) / 3
    xx, yy, zz = (e - offset for e in energies[:3])
    xy, xz, yz = ((energies[i] - energies[i + 1]) / 2 for i in (3, 5, 7))
    tensor = ((xx, xy, xz), (xy, yy, yz), (xz, yz, zz))
    for value, axis in zip(SPECTRUM, AXES, strict=True):
        assert all(sumprod(row, axis) == value * component for row, component in zip(tensor, axis, strict=True))

    record = {
        "model": "synthetic quadratic anisotropy",
        "directions": DIRECTIONS,
        "energies_mev": energies,
        "offset_mev": offset,
        "tensor_mev": tensor,
        "spectrum_mev": SPECTRUM,
        "easy_direction": AXES[0],
        "minimum_mev": energy(AXES[0]),
        "held_out_direction": HELD_OUT,
        "held_out_mev": energy(HELD_OUT),
    }
    print(json.dumps(record, default=str))
