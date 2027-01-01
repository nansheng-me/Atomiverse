"""Periodic k + q on one full, uniformly shifted reciprocal mesh."""

from math import prod

import numpy as np


def _triplet(values, name):
    if (
        not isinstance(values, tuple | list | range | np.ndarray)
        or (isinstance(values, np.ndarray) and values.ndim != 1)
        or len(values) != 3
    ):
        raise ValueError(f"{name} must have shape (3,)")
    if any(isinstance(v, bool | np.timedelta64) or not isinstance(v, int | np.integer) for v in values):
        raise TypeError(f"{name} must contain three integers")
    return tuple(map(int, values))


def map_k_plus_q(mesh, q_steps):
    """Return destination indices (N,) and signed reciprocal wraps (N, 3) on CPU.

    For positive dimensions n and integer steps t, source label a represents
    origin + a/n, with z varying fastest. The destination b satisfies
    k_a + t/n = k_b + G. All coordinates are fractional reciprocal units.
    """
    mesh = _triplet(mesh, "mesh")
    steps = _triplet(q_steps, "q_steps")
    if min(mesh) <= 0:
        raise ValueError("mesh dimensions must be positive")
    if prod(mesh) > np.iinfo(np.intp).max // (3 * np.dtype(np.int64).itemsize):
        raise OverflowError("wrap array exceeds the addressable size")
    limits = np.iinfo(np.int64)
    if any(t < limits.min or t + n - 1 > limits.max for n, t in zip(mesh, steps, strict=True)):
        raise OverflowError("translated mesh labels must fit in signed 64 bits")

    wraps = np.empty((*mesh, 3), dtype=np.int64)
    coordinates = []
    for axis, (n, t) in enumerate(zip(mesh, steps, strict=True)):
        quotient, remainder = np.divmod(np.arange(n, dtype=np.int64) + t, n)
        shape = [1, 1, 1]
        shape[axis] = n
        wraps[..., axis] = quotient.reshape(shape)
        coordinates.append(remainder.reshape(shape))
    destinations = np.ravel_multi_index(coordinates, mesh)
    return destinations.ravel(), wraps.reshape(-1, 3)
