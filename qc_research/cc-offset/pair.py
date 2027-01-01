"""Projected coupled cluster for one isolated pair on the CPU."""

from math import fsum, hypot, isfinite
from typing import NamedTuple


class PairResult(NamedTuple):
    """Energies in Hartree and the dimensionless double excitation amplitude."""

    reference: float
    total: float
    correlation: float
    t: float


def solve(h_i: float, h_a: float, u_i: float, u_a: float, g: float) -> PairResult:
    """Solve the lower paired state. Supply both actual interactions, including shifts, in Hartree."""
    if not all(map(isfinite, (h_i, h_a, u_i, u_a, g))):
        raise ValueError("Pair inputs must be finite")
    # Sum all signed terms together. Doubling either orbital energy first can overflow.
    gap_error = "The excited pair must have a finite positive diagonal gap"
    try:
        gap = fsum((h_a, -h_i, h_a, -h_i, u_a, -u_i))
    except OverflowError as exc:
        raise ValueError(gap_error) from exc
    if not isfinite(gap) or gap <= 0:
        raise ValueError(gap_error)

    # Rationalize the small root of g + gap*t - g*t**2 = 0, including g = 0.
    half = gap / 2
    denominator = half + hypot(half, g)
    if not isfinite(denominator) or denominator == 0:
        raise ValueError("Pair amplitude denominator outside floating-point range")
    t = -g / denominator
    correlation = g * t
    reference = 2 * h_i + u_i
    total = reference + correlation
    if not isfinite(reference) or not isfinite(total):
        raise ValueError("Pair energy outside floating-point range")
    return PairResult(reference, total, correlation, t)
