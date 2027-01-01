"""CPU model of spin-conserving UCCSD excitation indexing."""

from dataclasses import dataclass
from math import comb, isqrt
from operator import index

import numpy as np


def _integer(value):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("expected an integer index, got a boolean")
    return index(value)


def _pair(rank):
    row = (1 + isqrt(1 + 8 * rank)) // 2
    return row, rank - comb(row, 2)


def _amplitudes(values, shape):
    array = np.asarray(values)
    if array.shape != shape:
        raise ValueError(f"expected shape {shape}, got {array.shape}")
    if array.dtype.kind not in "fiu":
        raise TypeError("expected real amplitudes")
    return np.asarray(array, dtype=np.float64)


@dataclass(frozen=True)
class Layout:
    """One spatial orbital count and two spin occupations, with alpha first on each axis."""

    n: int
    oa: int
    ob: int

    def __post_init__(self):
        for name in ("n", "oa", "ob"):
            object.__setattr__(self, name, _integer(getattr(self, name)))
        if self.n < 1 or not (0 <= self.oa <= self.n and 0 <= self.ob <= self.n):
            raise ValueError("require n > 0 and both occupations in [0, n]")

    @property
    def shape(self):
        """Combined occupied and virtual dimensions of T1."""
        occupied = self.oa + self.ob
        return occupied, 2 * self.n - occupied

    @property
    def sizes(self):
        """Lengths of the alpha singles, aa, beta singles, bb and ab sectors."""
        va, vb = self.n - self.oa, self.n - self.ob
        return (
            self.oa * va,
            comb(self.oa, 2) * comb(va, 2),
            self.ob * vb,
            comb(self.ob, 2) * comb(vb, 2),
            self.oa * self.ob * va * vb,
        )

    def decode(self, rank):
        """Map a zero-based vector rank to (i, a) for T1 or (i, j, a, b) for T2."""
        rank = _integer(rank)
        sa, da, sb, db, mixed = self.sizes
        if not 0 <= rank < sa + da + sb + db + mixed:
            raise IndexError("rank outside the packed vector")
        va, vb = self.n - self.oa, self.n - self.ob
        for singles, doubles, v, oi, vi in ((sa, da, va, 0, 0), (sb, db, vb, self.oa, va)):
            if rank < singles:
                i, a = divmod(rank, v)
                return oi + i, vi + a
            rank -= singles
            if rank < doubles:
                occupied, virtual = divmod(rank, comb(v, 2))
                i, j = _pair(occupied)
                a, b = _pair(virtual)
                return oi + i, oi + j, vi + a, vi + b
            rank -= doubles
        rank, b = divmod(rank, vb)
        rank, a = divmod(rank, va)
        i, j = divmod(rank, self.ob)
        return i, self.oa + j, a, va + b

    def _blocks(self, vector):
        """Yield dense selectors and their packed views in sector order."""
        sa, da, sb, db, mixed = np.split(vector, np.cumsum(self.sizes[:-1]))
        va, vb = self.n - self.oa, self.n - self.ob
        alpha_o, beta_o = slice(0, self.oa), slice(self.oa, None)
        alpha_v, beta_v = slice(0, va), slice(va, None)
        for o, v, no, nv, singles, doubles in (
            (alpha_o, alpha_v, self.oa, va, sa, da),
            (beta_o, beta_v, self.ob, vb, sb, db),
        ):
            yield (o, v), singles.reshape(no, nv)
            if doubles.size:
                i, j = np.tril_indices(no, -1)
                a, b = np.tril_indices(nv, -1)
                rows = (i[:, None] + o.start, j[:, None] + o.start)
                yield (*rows, a + v.start, b + v.start), doubles.reshape(i.size, a.size)
        yield (alpha_o, beta_o, alpha_v, beta_v), mixed.reshape(self.oa, self.ob, va, vb)

    def pack(self, t1, t2):
        """Gather canonical elements. Inputs must conserve spin and T2 must be antisymmetric in both pairs."""
        no, nv = self.shape
        t1 = _amplitudes(t1, (no, nv))
        t2 = _amplitudes(t2, (no, no, nv, nv))
        vector = np.empty(sum(self.sizes))
        for selectors, block in self._blocks(vector):
            block[...] = (t1 if len(selectors) == 2 else t2)[selectors]
        return vector

    def unpack(self, vector):
        """Expand a real packed vector into full float64 T1 and T2 with both exchange signs."""
        vector = _amplitudes(vector, (sum(self.sizes),))
        no, nv = self.shape
        t1 = np.zeros((no, nv))
        t2 = np.zeros((no, no, nv, nv))
        for selectors, block in self._blocks(vector):
            if len(selectors) == 2:
                t1[selectors] = block
                continue
            i, j, a, b = selectors
            t2[i, j, a, b] = block
            if block.ndim == 4:
                # Mixed-spin slices have one axis per index. Pair grids already broadcast in rank order.
                t2[j, i, b, a] = block.transpose(1, 0, 3, 2)
                np.negative(block.swapaxes(0, 1), out=t2[j, i, a, b])
                np.negative(block.swapaxes(2, 3), out=t2[i, j, b, a])
            else:
                t2[j, i, b, a] = block
                t2[j, i, a, b] = t2[i, j, b, a] = -block
        return t1, t2
