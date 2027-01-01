"""CPU indexing for zero-transfer electron-hole transitions."""

from bisect import bisect_right
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass, field
from operator import index
from typing import SupportsIndex


def _integer(value: SupportsIndex) -> int:
    if isinstance(value, bool):
        raise TypeError("band counts and indices must be integers, not booleans")
    return index(value)


@dataclass(frozen=True, slots=True)
class TransitionBasis:
    """Map vertical transitions in input k order, with the empty band varying fastest.

    Supply one positive (occupied, empty) pair per k point. Each occupied
    sector starts at band zero and is immediately followed by the empty sector.
    """

    counts: tuple[tuple[int, int], ...]
    _offsets: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __init__(self, counts: Iterable[tuple[SupportsIndex, SupportsIndex]]):
        if isinstance(counts, (Mapping, Set)):
            raise TypeError("k points must be supplied in order")
        pairs = []
        offsets = [0]
        for pair in counts:
            if isinstance(pair, (Mapping, Set, str, bytes, bytearray)):
                raise TypeError("expected an ordered (occupied, empty) pair")
            occupied, empty = pair
            occupied, empty = _integer(occupied), _integer(empty)
            if occupied <= 0 or empty <= 0:
                raise ValueError("both band counts must be positive")
            pairs.append((occupied, empty))
            offsets.append(offsets[-1] + occupied * empty)
        if not pairs:
            raise ValueError("at least one k point is required")
        object.__setattr__(self, "counts", tuple(pairs))
        object.__setattr__(self, "_offsets", tuple(offsets))

    @property
    def size(self) -> int:
        """Total number of transitions across all k points."""
        return self._offsets[-1]

    def index(self, k: SupportsIndex, i: SupportsIndex, a: SupportsIndex) -> int:
        """Return the zero-based position of occupied i and absolute empty band a at k."""
        k, i, a = _integer(k), _integer(i), _integer(a)
        if not 0 <= k < len(self.counts):
            raise IndexError("k point outside this basis")
        occupied, empty = self.counts[k]
        if not 0 <= i < occupied or not occupied <= a < occupied + empty:
            raise IndexError("expected an occupied i and an absolute empty a at this k point")
        return self._offsets[k] + i * empty + (a - occupied)

    def transition(self, p: SupportsIndex) -> tuple[int, int, int]:
        """Return (k, i, a) for a flat position in [0, size)."""
        p = _integer(p)
        if not 0 <= p < self.size:
            raise IndexError("position outside this basis")
        k = bisect_right(self._offsets, p) - 1
        occupied, empty = self.counts[k]
        i, j = divmod(p - self._offsets[k], empty)
        return k, i, occupied + j
