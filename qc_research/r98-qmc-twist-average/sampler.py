"""Fixed-particle twist averaging of a spin-degenerate square lattice gas."""

from decimal import Context, Decimal, localcontext
from math import fsum, tau, ulp
from operator import index
from typing import NamedTuple

import numpy as np


class Sample(NamedTuple):
    """One signed twist in turns, with total energy and gap in hopping units."""

    twist: tuple[int | float, int | float]
    weight: float
    energy: float
    gap: float
    occupations: np.ndarray


def _full_turn():
    """Sum 12 asin(1/2) at the working precision. Successive ratios are below 1/4."""
    term = total = Decimal(6)
    n = 1
    while True:
        term = term * (n * n) / (4 * (n + 1) * (n + 2))
        previous, total = total, total + term
        if total == previous:
            return total
        n += 2


def _axis_energy(mode, length, shift, turn):
    """Evaluate 2 - 2 cos(k) for a frontier mode in the caller's decimal context."""
    numerator, denominator = shift.as_integer_ratio()
    period = length * denominator
    offset = (int(mode) * denominator + numerator) % period
    angle = turn * min(offset, period - offset) / period
    # On [0, pi] the alternating terms decrease from degree two onward.
    factor = -angle * angle
    term = cosine = Decimal(1)
    k = 2
    while True:
        term *= factor / (k * (k - 1))
        previous, cosine = cosine, cosine + term
        if cosine == previous:
            return 2 - 2 * cosine
        k += 2


def _solve(shape, pairs, twist, weight):
    """Diagonalize the periodic hopping operator in the translation eigenbasis."""
    column = np.zeros(shape, dtype=np.complex128)
    column[0, 0] = 4
    for line, shift in zip((column[:, 0], column[0, :]), twist, strict=True):
        # Reduce the magnitude first so opposite twists have conjugate link phases.
        turns = float(abs(shift) % line.size) / line.size
        phase = np.exp((-1j if shift < 0 else 1j) * tau * turns)
        # Both links contribute even when they land on the same site.
        line[-1] -= phase
        line[1 % line.size] -= phase.conjugate()

    # Every column is a translation of H[:, 0]. Its FFT labels even nearly tied levels.
    levels = np.fft.fft2(column).real.ravel()
    order = np.argsort(levels)
    occupied, empty = levels[order[pairs - 1 : pairs + 1]]
    gap = float(empty - occupied)
    cutoff = 1e-10
    # Allow for FFT roundoff on the [0, 8] band only when choosing how to evaluate the gap.
    window = 64 * ulp(8.0)
    if abs(gap - cutoff) <= window:
        # FFT roundoff can reorder modes within either shell. Keep both
        # axis sums and the final subtraction precise even when they cancel.
        start = np.searchsorted(levels, occupied - window, sorter=order)
        stop = np.searchsorted(levels, empty + window, side="right", sorter=order)
        split = pairs - start
        frontier = np.unravel_index(order[start:stop], shape)
        cutoff = Decimal(str(cutoff))
        precision = 40
        while True:
            with localcontext(Context(prec=precision)):
                turn = _full_turn()
                energies = [
                    _axis_energy(i, shape[0], twist[0], turn) + _axis_energy(j, shape[1], twist[1], turn)
                    for i, j in zip(*frontier, strict=True)
                ]
                gap = min(energies[split:]) - max(energies[:split])
                # Allow guard digits for series accumulation and cancellation
                # on the unit energy scale before deciding the strict inequality.
                if abs(gap - cutoff) > Decimal(precision**2).scaleb(6 - precision):
                    break
                precision *= 2
    if not gap > cutoff:
        raise ValueError(f"unresolved shell gap at twist {twist}")
    filled = order[:pairs]
    occupations = np.zeros(shape)
    occupations.flat[filled] = 2
    return Sample(twist, weight, 2 * fsum(levels[filled]), float(gap), occupations)


def _component(value):
    # Only unpack numeric scalars. Nanosecond dates and durations also yield ints via item().
    if isinstance(value, np.generic) and value.dtype.kind in "iuf":
        value = value.item()
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        return value
    raise ValueError("twist components must be finite real numbers")


def twist_average(shape=(4, 3), electrons=8, seeds=((1 / 8, 1 / 4), (3 / 8, 3 / 8))):
    """Return (samples, mean energy) for equal-weight ± seeds in turns on a closed shell.

    Each seed is a pair of finite, unmasked Python or NumPy integer or
    floating-point scalars. Other components, including booleans, Fraction,
    datetime64 and timedelta64, raise ValueError.
    """
    nx, ny = map(index, shape)
    if min(nx, ny) < 1:
        raise ValueError("lattice dimensions must be positive")
    pairs, unpaired = divmod(index(electrons), 2)
    if unpaired or not 0 < pairs < nx * ny:
        raise ValueError("need an even electron count strictly between zero and full filling")

    # Index the original rows to preserve masks, scalar types and large integer labels.
    seed_error = "provide at least one two-component seed"
    shifts = []
    try:
        for i in range(len(seeds)):
            if isinstance(seeds, np.ndarray):
                if seeds.ndim != 2 or seeds.shape[1] != 2:
                    raise ValueError(seed_error)
                x, y = seeds[i, 0], seeds[i, 1]
            else:
                row = seeds[i]
                if isinstance(row, (bytes, np.void)) or len(row) != 2:
                    raise ValueError(seed_error)
                x, y = row[0], row[1]
            shifts.append((_component(x), _component(y)))
    except (TypeError, KeyError, IndexError) as exc:
        raise ValueError(seed_error) from exc
    if not shifts:
        raise ValueError(seed_error)
    weight = 1 / (2 * len(shifts))
    samples = tuple(_solve((nx, ny), pairs, (sign * x, sign * y), weight) for x, y in shifts for sign in (1, -1))
    return samples, fsum(s.weight * s.energy for s in samples)
