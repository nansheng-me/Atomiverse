"""Exact CPU thermodynamics of the equilateral spin-1/2 antiferromagnet."""

from itertools import combinations

import numpy as np


def _exchange_block(up):
    """Represent each product state by the bits of its up spins."""
    states = [bits for bits in range(8) if bits.bit_count() == up]
    block = np.zeros((len(states), len(states)))
    for column, bits in enumerate(states):
        for i, j in combinations(range(3), 2):
            pair = (1 << i) | (1 << j)
            if (bits & pair).bit_count() == 1:
                block[column, column] -= 0.25
                block[states.index(bits ^ pair), column] += 0.5
            else:
                block[column, column] += 0.25
    return block


def _spectrum():
    levels = [np.linalg.eigvalsh(_exchange_block(up)) for up in range(4)]
    exchange = np.concatenate(levels)
    # Each block has constant diagonal and constant off-diagonal in units of
    # 1/4. Restore this exact grid so roundoff cannot split a ground multiplet.
    quarters = np.rint(4 * exchange) / 4
    if not np.allclose(exchange, quarters, atol=16 * np.finfo(float).eps, rtol=0):
        raise ArithmeticError("unexpected exchange spectrum for the equilateral triangle")
    return quarters, np.repeat(np.arange(4) - 1.5, [len(block) for block in levels])


_SPECTRUM = _spectrum()


def thermodynamics(h, temperature):
    """Return (M, C_h, S) per triangle for broadcastable fields and positive temperatures.

    Complex values, including those in object arrays, raise ValueError even with zero imaginary part.
    """
    field, temp = np.asarray(h), np.asarray(temperature)
    for name, values in (("field", field), ("temperature", temp)):
        if np.iscomplexobj(values) or (values.dtype == object and any(map(np.iscomplexobj, values.flat))):
            raise ValueError(f"{name} must be real")
    field = field.astype(np.float64, copy=False)
    temp = temp.astype(np.float64, copy=False)
    if not np.isfinite(field).all():
        raise ValueError("field must be finite")
    if not np.isfinite(temp).all() or np.any(temp <= 0):
        raise ValueError("temperature must be finite and positive")

    exchange, projections = _SPECTRUM
    # Measure energies from the field-aligned exchange ground state. Integer
    # projection differences preserve tiny gaps near zero and the crossing.
    ground = exchange.argmin()
    m0 = np.copysign(projections[ground], field)[..., None]
    # Rescale only where the full Zeeman gap 3|h| could overflow.
    scale = np.where(np.abs(field) > np.finfo(float).max / 4, 0.25, 1.0)[..., None]
    energy = scale * (exchange - exchange[ground]) - (scale * field[..., None]) * (projections - m0)
    gap = energy - energy.min(axis=-1, keepdims=True)
    with np.errstate(over="ignore", under="ignore"):
        x = (gap / temp[..., None]) / scale
        weights = np.exp(-x)
    # Levels with underflowed weights contribute zero even if gap/T overflowed.
    x = np.where(weights == 0, 0, x)
    z = weights.sum(axis=-1)
    p = weights / z[..., None]
    mean = (p * x).sum(axis=-1)
    heat = (p * (x - mean[..., None]) ** 2).sum(axis=-1)
    return p @ projections, heat, np.log(z) + mean
