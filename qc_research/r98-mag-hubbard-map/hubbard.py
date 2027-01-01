"""Singlet–triplet splitting of a half-filled, symmetric Hubbard dimer."""

from math import hypot, isfinite
from typing import NamedTuple


class Exchange(NamedTuple):
    """Exact and leading-order gaps in units of t, and the fractional overestimate."""

    gap: float
    superexchange: float | None
    fractional_error: float | None


def exchange(x: float) -> Exchange:
    """Evaluate the dimer at x = U/t. The strong-coupling terms are undefined at zero."""
    if not isfinite(x) or x < 0:
        raise ValueError("U/t must be finite and nonnegative")

    # Halve before adding to avoid overflow even at the largest finite ratio.
    half = 0.5 * x
    gap = 4.0 / (hypot(half, 2.0) + half)
    if x == 0:
        return Exchange(gap, None, None)

    # gap * (x + gap) = 4, so the relative error needs no subtraction.
    return Exchange(gap, 4.0 / x, gap / x)
