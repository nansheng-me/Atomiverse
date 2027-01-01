"""CPU sampling of the shifted stochastic series for a spin-half dimer."""

from fractions import Fraction
from math import isfinite
from numbers import Integral, Real

import numpy as np


class Dimer:
    """Finite order law for exchange j, inverse temperature beta and orders 0..cutoff."""

    def __init__(self, j: float, beta: float, cutoff: int):
        if not all(
            isinstance(value, Real) and not isinstance(value, bool) and isfinite(value) and value > 0
            for value in (j, beta)
        ):
            raise ValueError("Exchange and inverse temperature must be finite and positive")
        j, beta = float(j), float(beta)
        x = j * beta
        if not isinstance(cutoff, Integral) or isinstance(cutoff, bool) or cutoff < 1:
            raise ValueError("The inclusive cutoff must be a positive integer")
        cutoff = int(cutoff)
        if not 0 < x < cutoff + 1:
            raise ValueError("Geometric moment bound requires 0 < beta * j < cutoff + 1")

        self._shift = j / 4
        self._beta = beta
        orders = np.arange(cutoff + 1, dtype=np.float64)
        # The identity has trace four. Every positive projector power has trace one.
        weights = np.empty_like(orders)
        weights[0] = 4
        with np.errstate(over="raise", under="raise"):
            np.cumprod(x / orders[1:], out=weights[1:])
            self._q = weights / weights.sum()
            last = self._q[-1]
            self._tail_bound = last * (x / (cutoff + 1)) / (1 - x / (cutoff + 2))
            self._bias_bound = last * j / (1 - x / (cutoff + 1))

        self._cdf = np.cumsum(self._q)
        if not np.isclose(self._cdf[-1], 1.0, atol=2e-14, rtol=0):
            raise ArithmeticError("Order probabilities do not sum to one")
        np.minimum(self._cdf, 1.0, out=self._cdf)
        self._cdf[-1] = 1.0
        if np.any(np.diff(self._cdf) < 0):
            raise ArithmeticError("Order CDF must be nondecreasing")
        self._q.setflags(write=False)

    @property
    def probabilities(self):
        """Read-only normalized probabilities in ascending order, including the identity."""
        return self._q.view()

    @property
    def tail_bound(self):
        """Upper bound on the omitted probability."""
        return self._tail_bound

    @property
    def bias_bound(self):
        """Upper bound on the positive energy bias per dimer."""
        return self._bias_bound

    @property
    def energy(self):
        """Exact finite-series mean energy per dimer, in the same units as j."""
        # n w_n = x w_{n-1} for n >= 2. Cancel the identity before rounding.
        return self._shift * (self._q[-1] - 3 * self._q[1:-1].sum())

    def sample(self, draws: int, seed: int):
        """Return integer counts for orders 0..cutoff and the sampled energy per dimer."""
        if not isinstance(draws, Integral) or isinstance(draws, bool) or draws < 1:
            raise ValueError("The number of draws must be a positive integer")
        if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        rng = np.random.Generator(np.random.PCG64(int(seed)))
        orders = np.searchsorted(self._cdf, rng.random(draws), side="right")
        counts = np.bincount(orders, minlength=self._q.size)
        total = sum(n * int(count) for n, count in enumerate(counts))
        mean = Fraction(total, int(draws))
        # Keep both terms exact through cancellation, even if mean / beta exceeds float64.
        energy = Fraction(self._shift) - mean / Fraction(self._beta)
        return counts, np.float64(energy)
