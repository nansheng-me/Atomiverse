"""Independent CPU samples of periodic two-spin paths in imaginary time."""

from math import expm1, isfinite
from operator import index

import numpy as np


def kink_counts(spins):
    """Count changes per spin along the last axis, including the closing link."""
    return np.count_nonzero(spins != np.roll(spins, 1, axis=-1), axis=-1)


def sample(m, n, *, seed, beta=1.25, j=0.7, gamma=0.8, max_proposals=None):
    """Return the mean and unbiased variance of total kinks over n accepted paths of m slices."""
    m, n = index(m), index(n)
    if m < 1 or n < 2:
        raise ValueError("Need at least one slice and two accepted paths")
    if not all(map(isfinite, (beta, j, gamma))) or beta <= 0 or gamma < 0:
        raise ValueError("Use finite parameters with beta > 0 and gamma >= 0")

    beta, j, gamma = map(float, (beta, j, gamma))
    remaining = 64 * n if max_proposals is None else index(max_proposals)
    rng = np.random.Generator(np.random.PCG64(seed))
    delta = beta / m
    p = -0.5 * expm1(-2 * delta * gamma)
    accepted = total = squares = 0
    while accepted < n:
        if remaining <= 0:
            raise RuntimeError(f"Proposal limit reached with {accepted} of {n} paths")
        batch = min(4096, remaining, 8 * (n - accepted))
        remaining -= batch
        flips = rng.random((batch, 2, m)) < p
        closed = (np.count_nonzero(flips, axis=-1) % 2 == 0).all(axis=1)
        # Start at slice zero. The last proposed link returns to that slice.
        steps = flips[closed]
        spins = np.empty(steps.shape, dtype=np.int8)
        spins[:, :, 0] = 1 - 2 * rng.integers(2, size=steps.shape[:2], dtype=np.int8)
        parity = np.bitwise_xor.accumulate(steps[:, :, :-1], axis=-1, dtype=np.int8)
        spins[:, :, 1:] = spins[:, :, :1] * (1 - 2 * parity)
        bond_sum = (spins[:, 0] * spins[:, 1]).sum(axis=1, dtype=np.int64)
        keep = rng.random(len(spins)) < np.exp(delta * j * bond_sum - beta * abs(j))
        paths = spins[keep][: n - accepted]
        counts = kink_counts(paths).sum(axis=1, dtype=np.int64)
        accepted += len(counts)
        total += int(counts.sum())
        squares += int(counts @ counts)

    return total / n, (n * squares - total**2) / (n * (n - 1))
