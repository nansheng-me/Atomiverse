"""Exact ground-space dimer order at the Majumdar-Ghosh point."""

from dataclasses import dataclass
from fractions import Fraction
from operator import index


@dataclass(frozen=True)
class DimerOrder:
    """Intensive observables of the normalized ground projector, in site order."""

    bond_mean: Fraction
    correlation: tuple[Fraction, ...]
    dimer_mean: Fraction
    variance: Fraction


def dimer_order(n: int) -> DimerOrder:
    """Evaluate the periodic spin-1/2 ring for even n >= 6 and J2/J1 = 1/2."""
    n = index(n)
    if n < 6 or n % 2:
        raise ValueError("Expected an even ring with at least six sites")

    # The inverse Gram matrix contributes the squared covering overlap t.
    t = Fraction(1, 2 ** (n - 2))
    bond = (Fraction(-3, 8) + t * Fraction(3, 4)) / (1 - t)
    disconnected = bond**2
    # B_0 squared, overlapping bonds, and disjoint bonds of each parity.
    same = Fraction(3, 16) - bond / 2 - disconnected
    adjacent = -t * Fraction(3, 16) / (1 - t) - disconnected
    odd = -t * Fraction(9, 16) / (1 - t) - disconnected
    even = odd + Fraction(9, 32) / (1 - t)
    correlation = (same, adjacent) + (even, odd) * (n // 2 - 2) + (even, adjacent)
    variance = (sum(correlation[::2]) - sum(correlation[1::2])) / n
    # Translation by one site reverses D and preserves the projector.
    return DimerOrder(bond, correlation, Fraction(0), variance)
