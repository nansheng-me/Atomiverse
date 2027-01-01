"""CPU model of an occupied-tiled, real, all-electron UMP2 transform."""

from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite
from operator import index

import numpy as np

_FIXED = 56 + 24 + 4  # Packet, Channels, mapped unsigned
_INT_MAX = 2**31 - 1


@dataclass(frozen=True)
class Plan:
    """Allocation sizes in bytes. A zero width denotes an empty calculation."""

    width: int
    blocks: tuple[str, ...]
    first_bytes: int
    second_bytes: int
    reduction_bytes: int

    @property
    def peak_bytes(self):
        return _FIXED + self.first_bytes + self.second_bytes + self.reduction_bytes


def plan(n, occupied, budget, free, reserve):
    """Find the largest safe width for a deterministic reserve(term_count) in bytes."""
    n, budget, free = map(index, (n, budget, free))
    oa, ob = map(index, occupied)
    if n <= 0 or not (0 <= oa <= n and 0 <= ob <= n) or min(budget, free) < 0:
        raise ValueError("Invalid orbital counts or byte limits")
    occ = {"a": oa, "b": ob}
    blocks = tuple(
        s + t for s, t in ("aa", "ab", "bb") if min(occ[s], n - occ[s], occ[t], n - occ[t]) >= (2 if s == t else 1)
    )
    available = min(budget, free - free // 5) - _FIXED
    if available < 0:
        raise MemoryError("Insufficient fixed storage")
    if not blocks:
        return Plan(0, (), 0, 0, 0)
    if n**3 > _INT_MAX:
        raise OverflowError("AO cube exceeds signed int32")

    first = 8 * n**3
    second = 8 * n**2 * max(n - occ[s] for s, _ in blocks)
    bound = min(max(occ[s] for s, _ in blocks), _INT_MAX // n**3, available // (first + second))
    for width in range(bound, 0, -1):
        reduction = 0
        for s, t in blocks:
            per_i = (n - occ[s]) * occ[t] * (n - occ[t])
            # A short block or tail can cost more than a full reduction.
            for w in {min(width, occ[s]), occ[s] % width} - {0}:
                needed = index(reserve(w * per_i))
                if needed < 0:
                    raise ValueError("Negative reduction reserve")
                reduction = max(reduction, needed)
        if width * (first + second) + reduction <= available:
            return Plan(width, blocks, width * first, width * second, reduction)
    raise MemoryError("Insufficient scratch for an occupied tile")


@dataclass(frozen=True)
class Tile:
    """One executed block interval, with local half-open byte ranges in its buffers."""

    block: str
    start: int
    stop: int
    first: tuple[int, int]
    second: tuple[int, int]
    slab: tuple[int, int]
    transformed: tuple[int, int]
    energy: float


@dataclass(frozen=True)
class Result:
    """Planned allocation, executed tiles and unscaled correlation energies in Hartree."""

    plan: Plan
    tiles: tuple[Tile, ...]

    @property
    def live_ends(self):
        return (
            max((max(t.first[1], t.transformed[1]) for t in self.tiles), default=0),
            max((t.second[1] for t in self.tiles), default=0),
        )

    @property
    def energies(self):
        aa, ab, bb = (fsum(t.energy for t in self.tiles if t.block == block) for block in ("aa", "ab", "bb"))
        return aa, ab, bb, ab, aa + bb, ab + (aa + bb)


def _extent(buffer, view):
    offset = view.ctypes.data - buffer.ctypes.data
    return offset, offset + view.nbytes


def _range_terms(g, left, right, same):
    """Stream exceptional tiles without squaring or dividing in binary64."""
    ei, ea = left
    ej, eb = right
    exact = Fraction.from_float
    for i, a, j, b in np.ndindex(g.shape):
        gap = (exact(ei[i]) - exact(ea[a])) + (exact(ej[j]) - exact(eb[b]))
        if gap >= 0:
            raise ValueError("Expected strictly negative MP2 denominators")
        value = exact(g[i, a, j, b])
        if same:
            value = (value - exact(g[i, b, j, a])) / 2
        yield float(value * value / gap)


def _reduce(g, workspace, left, right, same):
    # Retry only when an intermediate exceeds the normal FP64 range.
    # Neither source integrals nor orbital energies alias the scratch planes.
    try:
        with np.errstate(under="raise", over="raise", invalid="raise", divide="raise"):
            return _reduce_fast(g, workspace, left, right, same)
    except FloatingPointError:
        try:
            return fsum(_range_terms(g, left, right, same))
        except OverflowError as exc:
            raise FloatingPointError("Nonfinite UMP2 energy") from exc


def _reduce_fast(g, workspace, left, right, same):
    # The last GEMM has consumed the slab. Reuse two of its N planes,
    # streaming one right virtual at a time with a strided exchange read.
    denominator, term = workspace[..., 0], workspace[..., 1]
    ei, ea = left
    ej, eb = right
    total = 0.0
    for b, energy in enumerate(eb):
        np.subtract(ei[:, None, None], ea[None, :, None], out=denominator)
        np.subtract(ej, energy, out=term[0, 0])
        denominator += term[0, 0]
        if denominator.max() >= 0:
            raise ValueError("Expected strictly negative MP2 denominators")
        if same:
            np.subtract(g[..., b], g[:, b, :, :].swapaxes(1, 2), out=term)
            np.square(term, out=term)
        else:
            np.square(g[..., b], out=term)
        term /= denominator
        total += term.sum()
    return float(total * (0.25 if same else 1.0))


def simulate(eri, coefficients, energies, occupied, budget, free, reserve):
    """Transform chemist's AO integrals and return a Result using the CPU model."""
    eri, coefficients, energies = map(np.asarray, (eri, coefficients, energies))
    n = len(eri)
    occupied = tuple(map(index, occupied))
    allocation = plan(n, occupied, budget, free, reserve)
    for data, shape in ((eri, (n,) * 4), (coefficients, (2, n, n)), (energies, (2, n))):
        if data.shape != shape or data.dtype != np.float64 or not (isfinite(data.min()) and isfinite(data.max())):
            raise ValueError(f"Expected finite real FP64 data of shape {shape}")
    if not allocation.width:
        return Result(allocation, ())

    spins = dict(zip("ab", zip(occupied, coefficients, energies, strict=True), strict=True))
    if not (eri.flags.f_contiguous or eri.flags.c_contiguous):
        raise ValueError("Expected contiguous AO integrals")
    ao = eri.reshape(n, n**3, order="A")
    first = np.empty(allocation.first_bytes // 8)
    second = np.empty(allocation.second_bytes // 8)
    tiles = []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for s, (oi, ci, ei) in spins.items():
            blocks = [block for block in allocation.blocks if block[0] == s]
            if not blocks:
                continue
            for start in range(0, oi, allocation.width):
                stop = min(start + allocation.width, oi)
                w = stop - start
                rows = w * (n - oi)
                one = first[: w * n**3].reshape(w, n**3, order="F")
                two = second[: rows * n**2].reshape(w, n - oi, n, n, order="F")
                np.matmul(ci[:, start:stop].T, ao, out=one)
                # Group the remaining two AO axes without copying a C-order ERI.
                axes = (3, 2, 0, 1) if eri.flags.f_contiguous else (1, 2, 0, 3)
                batches = one.reshape(w, n, n, n, order="F").transpose(axes)
                np.matmul(batches, ci[:, oi:], out=two.transpose(3, 2, 0, 1))
                pairs = two.reshape(rows, n, n, order="F").transpose(2, 0, 1)

                for block in blocks:
                    oj, cj, ej = spins[block[1]]
                    size = rows * oj * n
                    slab = first[:size].reshape(rows, oj, n, order="F")
                    tile = first[size : size + rows * oj * (n - oj)].reshape(rows * oj, n - oj, order="F")
                    np.matmul(pairs, cj[:, :oj], out=slab.transpose(2, 0, 1))
                    np.matmul(slab.reshape(rows * oj, n, order="F"), cj[:, oj:], out=tile)
                    energy = _reduce(
                        tile.reshape(w, n - oi, oj, n - oj, order="F"),
                        slab.reshape(w, n - oi, oj, n, order="F"),
                        (ei[start:stop], ei[oi:]),
                        (ej[:oj], ej[oj:]),
                        s == block[1],
                    )
                    tiles.append(
                        Tile(
                            block,
                            start,
                            stop,
                            _extent(first, one),
                            _extent(second, two),
                            _extent(first, slab),
                            _extent(first, tile),
                            energy,
                        )
                    )
    result = Result(allocation, tuple(tiles))
    if not all(map(isfinite, result.energies)):
        raise FloatingPointError("Nonfinite UMP2 energy")
    return result
