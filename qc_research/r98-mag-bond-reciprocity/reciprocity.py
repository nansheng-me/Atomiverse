"""Unique periodic exchange bonds in the convention E = u.T @ J @ v."""

from collections.abc import Sequence
from operator import index

import numpy as np


def _endpoint(site, cell):
    try:
        x, y, z = cell
        # index() can return the hidden integer of a masked scalar.
        if any(isinstance(n, (bool, np.bool_)) or np.ma.is_masked(n) for n in (site, x, y, z)):
            raise ValueError
        return index(site), (index(x), index(y), index(z))
    except (TypeError, ValueError) as exc:
        raise ValueError("expected an unmasked integer site and three unmasked integer cell indices") from exc


def _key(start, end):
    i, a = _endpoint(*start)
    j, b = _endpoint(*end)
    r = tuple(y - x for x, y in zip(a, b, strict=True))
    forward = (i, j, r)
    reverse = (j, i, tuple(-x for x in r))
    if reverse == forward:
        raise ValueError("identical endpoints describe an onsite term")
    return (reverse, True) if reverse < forward else (forward, False)


def _has_mask(value):
    # Array conversion can discard the mask of a scalar inside a nested sequence.
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_has_mask(item) for item in value)
    return np.ma.is_masked(value)


class ExchangeBonds:
    """Index one (start, end, J) per physical bond. Endpoint indices and J must be unmasked."""

    def __init__(self, records):
        self._bonds = {}
        for number, (start, end, tensor) in enumerate(records):
            key, flipped = _key(start, end)
            if _has_mask(tensor):
                raise ValueError("exchange tensor contains masked entries")
            raw = np.asarray(tensor)
            if raw.shape != (3, 3) or raw.dtype.kind not in "iuf":
                raise ValueError("expected a real 3x3 exchange tensor")
            # Convert the original entries. Inference can round mixed lists to float64.
            block = np.array(tensor, dtype=np.longdouble)
            if not np.isfinite(block).all():
                raise ValueError("expected finite exchange entries")
            if np.finfo(np.longdouble).nmant < 63:
                entries = np.asarray(tensor, dtype=object)
                for value, stored_value in zip(entries.flat, block.flat, strict=True):
                    if isinstance(value, (int, np.integer)) and int(stored_value) != int(value):
                        raise ValueError("exchange integer loses precision in long double")
            canonical = block.T if flipped else block
            first, was_flipped, stored = self._bonds.setdefault(key, (number, flipped, canonical))
            if first == number:
                continue
            reversed_order = flipped != was_flipped
            direction = "reverse" if reversed_order else "same-direction"
            if np.allclose(stored, canonical, atol=np.longdouble("1e-12"), rtol=0):
                problem = "duplicate"
            else:
                problem = "reciprocity failure" if reversed_order else "tensor mismatch"
            raise ValueError(f"{direction} {problem} at records {first} and {number}")

    def tensor(self, start, end):
        """Return a copy of the exchange matrix for the requested direction."""
        key, flipped = _key(start, end)
        _, _, block = self._bonds[key]
        return (block.T if flipped else block).copy()

    def dm(self, start, end):
        """Return the vector multiplying the cross product of the two spins."""
        block = self.tensor(start, end)
        half = 0.5 * block
        skew = half - half.T
        return skew[[1, 2, 0], [2, 0, 1]]
