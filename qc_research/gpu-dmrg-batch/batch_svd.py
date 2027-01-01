"""CPU simulation of shape-grouped, untruncated real sector SVDs."""

from collections.abc import Hashable, Iterable, Mapping, Sized
from dataclasses import dataclass
from itertools import accumulate, chain, groupby

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class PackedBatch:
    """Element boundaries include the end. Only values and offsets use physical order."""

    ids: tuple[Hashable, ...]
    shapes: tuple[tuple[int, int], ...]
    order: tuple[int, ...]
    inverse: tuple[int, ...]
    offsets: tuple[int, ...]
    values: np.ndarray
    rows: tuple[int, ...]
    columns: tuple[int, ...]
    bonds: tuple[int, ...]

    def svd(self, *, solver=np.linalg.svd):
        """Return snapshots of thin (U, s, Vh) in input order.

        Raise ValueError for invalid factor shapes or nonfinite or masked entries.
        """
        factors = []
        for shape, group in groupby(self.order, key=self.shapes.__getitem__):
            start = len(factors)
            stop = start + len(tuple(group))
            stack = self.values[self.offsets[start] : self.offsets[stop]].reshape(-1, *shape)
            u, s, vh = solver(stack, full_matrices=False)
            g, m, n = stack.shape
            k = min(m, n)
            for name, factor, expected in (("U", u, (g, m, k)), ("s", s, (g, k)), ("Vh", vh, (g, k, n))):
                actual = np.shape(factor)
                if actual != expected:
                    raise ValueError(
                        f"solver returned {name} shape {actual}, expected {expected} for one factorization per sector"
                    )
                # A masked reduction would skip entries that np.copy later exposes.
                finite = np.ma.filled(np.isfinite(factor), False).reshape(g, -1).all(axis=1)
                if not finite.all():
                    sector = self.ids[self.order[start + finite.argmin()]]
                    raise ValueError(f"solver returned nonfinite {name} for sector {sector!r}")
            # The next group may reuse the solver's output buffers.
            factors.extend(zip(np.copy(u), np.copy(s), np.copy(vh), strict=True))
        return tuple(factors[p] for p in self.inverse)


def _snapshot(label, value, ndim):
    if isinstance(value, (int, float, complex, str, bytes, np.generic)):
        return value
    # Visit indexed sequences before NumPy can discard nested masks or reuse a row.
    if (
        ndim
        and not isinstance(value, (np.ndarray, memoryview, Mapping))
        and isinstance(value, Sized)
        and hasattr(value, "__getitem__")
    ):
        return [_snapshot(label, item, ndim - 1) for item in value]
    # An array provider can expose both a mask and borrowed storage through __array__.
    array = np.asanyarray(value)
    if np.ma.is_masked(array):
        raise ValueError(f"sector {label!r} contains masked entries")
    return np.copy(array)


def pack(sectors: Iterable[tuple[Hashable, ArrayLike]]) -> PackedBatch:
    """Snapshot each (ID, real matrix) pair as yielded, then group by first-seen shape.

    Indexed matrices may reuse a row buffer between reads.
    Raise ValueError naming the sector for masked matrices, rows or scalars.
    """
    blocks = []
    labels = {}
    groups = {}
    for label, matrix in sectors:
        if label in labels:
            raise ValueError(f"duplicate sector ID {label!r}")
        block = np.asarray(_snapshot(label, matrix, ndim=2))
        if block.ndim != 2 or not block.size or block.dtype.kind not in "iuf":
            raise ValueError("each sector needs a nonempty real numeric matrix")
        labels[label] = None
        groups.setdefault(block.shape, []).append(len(blocks))
        blocks.append(block)
    if not blocks:
        raise ValueError("expected at least one sector")

    shapes = tuple(block.shape for block in blocks)
    order = tuple(chain.from_iterable(groups.values()))
    offsets = tuple(accumulate((blocks[i].size for i in order), initial=0))
    values = np.concatenate([blocks[i] for i in order], axis=None, dtype=np.float64)
    inverse = [0] * len(blocks)
    for p, i in enumerate(order):
        inverse[i] = p
    if not np.isfinite(values).all():
        raise ValueError("sector entries must be finite in float64")
    values.setflags(write=False)
    return PackedBatch(
        ids=tuple(labels),
        shapes=shapes,
        order=order,
        inverse=tuple(inverse),
        offsets=offsets,
        values=values,
        rows=tuple(accumulate((m for m, _ in shapes), initial=0)),
        columns=tuple(accumulate((n for _, n in shapes), initial=0)),
        bonds=tuple(accumulate(map(min, shapes), initial=0)),
    )
