"""Collinear fully localized limit double counting for one correlated shell."""

from fractions import Fraction
from math import inf, isfinite
from numbers import Integral, Real


def fll_shifts(n_up: int, n_down: int, u_ev: float, j_ev: float) -> tuple[float, float]:
    """Return (V_up, V_down) in eV to subtract from the impurity self-energy.

    Supply nonnegative integer counts within the shell capacity and finite
    real interactions in eV. The caller knows the number of shell orbitals.
    """
    for count in (n_up, n_down):
        if isinstance(count, bool) or not isinstance(count, Integral):
            raise TypeError("spin counts must be integers")
        if count < 0:
            raise ValueError("spin counts must be nonnegative")
    if not isinstance(u_ev, Real) or not isinstance(j_ev, Real):
        raise TypeError("U and J must be real numbers in eV")

    up, down = int(n_up), int(n_down)
    u, j = float(u_ev), float(j_ev)
    if not isfinite(u) or not isfinite(j):
        raise ValueError("U and J must be finite in eV")

    total = up + down
    # Keep both products exact so cancellation happens before binary64 rounding.
    twice_common = Fraction(u) * (2 * total - 1)
    exchange = Fraction(j)

    def shift(count: int) -> float:
        twice = twice_common - exchange * (2 * count - 1)
        try:
            return float(twice / 2)
        except OverflowError:
            return inf if twice > 0 else -inf

    return shift(up), shift(down)
