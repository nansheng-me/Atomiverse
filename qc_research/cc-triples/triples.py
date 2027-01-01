"""Restricted CCSD(T) virtual triples before occupied-index contraction."""

from collections.abc import Iterator


def multiplicity(a: int, b: int, c: int) -> int:
    """Count distinct orderings of three orbital labels supplied in any order."""
    if a == b:
        return 1 if b == c else 3
    return 3 if a == c or b == c else 6


def virtual_triples(v: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield (a, b, c, multiplicity) in lexicographic order for v virtual orbitals."""
    if v < 0:
        raise ValueError("The number of virtual orbitals must be nonnegative")
    for a in range(v):
        for b in range(a + 1):
            for c in range(b + 1):
                yield a, b, c, multiplicity(a, b, c)
