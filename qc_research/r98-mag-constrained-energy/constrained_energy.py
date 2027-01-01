"""Remove local angular restraints before differentiating a CPU energy scan."""

from math import cos, fsum, isfinite, sin
from typing import NamedTuple

_STEP = 1 / 256


class Measurement(NamedTuple):
    """Total energy, angular fields and positive stiffnesses in site order."""

    total: float
    fields: tuple[float, float]
    stiffnesses: tuple[float, float]

    @property
    def penalty(self):
        """Recover the harmonic penalty using only the reported fields and stiffnesses."""
        b1, b2 = self.fields
        k1, k2 = self.stiffnesses
        return b1 * b1 / (2 * k1) + b2 * b2 / (2 * k2)


def measure(theta, scale):
    """Evaluate one pair of planar unit moments at unwrapped separation theta (rad)."""
    theta, scale = float(theta), float(scale)
    if not isfinite(theta):
        raise ValueError("theta must be finite")
    if not isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    a, b = theta / 2, -theta / 2
    ax, ay = cos(a), sin(a)
    bx, by = ax, -ay  # Reflection across x gives the moment at b = -a.
    exchange = -1.5 * (ax * bx + ay * by)
    da, db = a - 0.25, b + 0.125
    k1, k2 = 2 * scale, scale
    total = exchange + (k1 * da * da + k2 * db * db) / 2
    return Measurement(total, (-k1 * da, -k2 * db), (k1, k2))


class Energy(NamedTuple):
    """Energy and derivatives with respect to the separation in radians."""

    value: float
    slope: float
    curvature: float


def _stencil(values):
    left2, left, center, right, right2 = values
    slope = fsum((left2, -8 * left, 8 * right, -right2)) / (12 * _STEP)
    curvature = fsum((-left2, 16 * left, -30 * center, 16 * right, -right2)) / (12 * _STEP**2)
    return Energy(center, slope, curvature)


def scan(theta, scale, sampler=measure):
    """Return physical and raw Energy from the same five sampler(angle, scale) calls."""
    theta, scale = float(theta), float(scale)
    corrected, totals = [], []
    for offset in (-2, -1, 0, 1, 2):
        sample = sampler(theta + offset * _STEP, scale)
        corrected.append(sample.total - sample.penalty)
        totals.append(sample.total)
    return _stencil(corrected), _stencil(totals)
