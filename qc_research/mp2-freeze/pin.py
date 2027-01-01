"""Exact MP2 reference in the original orbital order, with energies in Hartree."""

from fractions import Fraction
from itertools import combinations, product

OCCUPIED = (-5, -2, -1, Fraction(-1, 2))
VIRTUAL = (Fraction(1, 2), 1)
# Pair indices run over (occupied, virtual) with the virtual index changing fastest.
PAIRS = range(1, len(OCCUPIED) * len(VIRTUAL) + 1)
INTEGRALS = tuple(tuple(Fraction(q * r + 16 * (q == r), 1024) for r in PAIRS) for q in PAIRS)


def spin_pair_energy(frozen):
    """Sum unordered spin pairs after excluding an iterable of original occupied labels."""
    frozen = frozenset(frozen)
    nvirtual = len(VIRTUAL)
    active = (i for i in range(len(OCCUPIED)) if i not in frozen)
    occupied = product(active, range(2))
    virtual = tuple(product(range(nvirtual), range(2)))
    energy = Fraction(0)
    for (i, s), (j, t) in combinations(occupied, 2):
        for (a, u), (b, w) in combinations(virtual, 2):
            direct = INTEGRALS[nvirtual * i + a][nvirtual * j + b] if s == u and t == w else 0
            exchange = INTEGRALS[nvirtual * i + b][nvirtual * j + a] if s == w and t == u else 0
            denominator = OCCUPIED[i] + OCCUPIED[j] - VIRTUAL[a] - VIRTUAL[b]
            energy += Fraction((direct - exchange) ** 2, denominator)
    return energy


if __name__ == "__main__":
    for labels in ((), (0,), (0, 1), (1,)):
        value = spin_pair_energy(labels)
        print(f"{labels}: {value} = {float(value):.17g} Ha")
