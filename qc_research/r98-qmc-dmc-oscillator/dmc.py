"""Fixed-population diffusion Monte Carlo for one 1D oscillator, ℏ = m = ω = 1."""

from math import sqrt
from operator import index

import numpy as np
from numpy.random import PCG64, Generator, SeedSequence


def _selection_cdf(log_weights: np.ndarray) -> np.ndarray:
    """Normalize in log-shifted form so even very small common weights survive."""
    if not np.isfinite(log_weights).all():
        raise ValueError("selection requires finite log weights")
    weights = log_weights - log_weights.max()
    np.exp(weights, out=weights)
    np.cumsum(weights, out=weights)
    weights /= weights[-1]
    return weights


class Oscillator:
    """Euler propagation with step h and trial wave function exp(-a x²/2)."""

    def __init__(self, h: float, a: float = 0.5):
        h, a = float(h), float(a)
        if not (0 < a <= 1 and 0 < h < 2 / a):
            raise ValueError("require 0 < a <= 1 and 0 < a*h < 2")
        self._a = a
        self._h = h

    def local_energy(self, x: np.ndarray) -> np.ndarray:
        """Evaluate HψT/ψT in oscillator units, squaring real coordinates in float64."""
        return 0.5 * (self._a + (1 - self._a**2) * np.square(x, dtype=np.float64))

    def _step(self, x: np.ndarray, energies: np.ndarray, rng: Generator) -> np.ndarray:
        cdf = _selection_cdf(-self._h * energies)
        parents = np.searchsorted(cdf, rng.random(x.size), side="right")
        return (1 - self._a * self._h) * x[parents] + sqrt(self._h) * rng.standard_normal(x.size)

    def run(self, n: int, seed: SeedSequence, *, discard: int, steps: int) -> tuple[float, float]:
        """Return early and late mixed energies after discarding the first updates.

        Counts accept Python and NumPy integers. Each half contains steps/2 populations of n walkers.
        """
        n, discard, steps = index(n), index(discard), index(steps)
        if n < 1 or discard < 0 or steps < 2 or steps % 2:
            raise ValueError("require positive population, nonnegative discard and positive even steps")
        rng = Generator(PCG64(seed))
        x = rng.standard_normal(n) / sqrt(2 * self._a)
        energies = self.local_energy(x)
        half = steps // 2
        totals = [0.0, 0.0]
        for i in range(-discard, steps):
            x = self._step(x, energies, rng)
            # Measure the offspring once and reuse E_L for their next selection.
            energies = self.local_energy(x)
            if i >= 0:
                totals[i // half] += float(energies.mean())
        return totals[0] / half, totals[1] / half
