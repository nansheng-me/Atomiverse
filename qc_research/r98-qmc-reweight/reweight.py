"""CPU importance sampling for the hydrogen trial orbital exp(-b r)."""

from decimal import Context, Decimal, localcontext
from math import isfinite
from numbers import Real
from typing import NamedTuple

import numpy as np


class Estimate(NamedTuple):
    """Energy in Hartree, effective sample size and low-overlap warning."""

    energy: float
    ess: float
    collapsed: bool


def _exponent(value):
    if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or value <= 0:
        raise ValueError("Expected a finite positive Slater exponent")
    return np.float64(value)


class HydrogenSample:
    """Own a common draw of radii (bohr) from the proposal with exponent a."""

    def __init__(self, radii, a: float):
        self._a = _exponent(a)
        r = np.asarray(radii)
        if r.ndim != 1 or not r.size or r.dtype.kind not in "iuf":
            raise ValueError("Expected a nonempty vector of real radii")
        # Own both arrays so changing the caller's radii cannot invalidate the inverse.
        self._r = np.array(r, dtype=np.float64, order="C", copy=True)
        if not np.isfinite(self._r).all() or np.any(self._r <= 0):
            raise ValueError("Radii must be finite and positive")
        with np.errstate(over="raise", under="ignore"):
            try:
                self._inverse = np.reciprocal(self._r)
            except FloatingPointError as exc:
                raise ValueError("Inverse radius exceeds float64 range") from exc

    def reweight(self, b: float) -> Estimate:
        """Estimate the energy at b (inverse bohr). Discard collapsed estimates."""
        b = _exponent(b)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            try:
                delta = self._a - b
                largest = self._r.max()
                # Check the largest absolute unshifted log weight for overflow.
                _ = 2 * (delta * largest)
                origin = largest if delta > 0 else self._r.min()
                weights = np.exp(2 * (delta * (self._r - origin)))
                total = float(weights.sum())
                sum_squares = float(np.dot(weights, weights))
                energy = self._energy(b, weights, total, origin)
            except (FloatingPointError, OverflowError) as exc:
                raise ValueError("Nonfinite log weight or local energy") from exc
        if not isfinite(energy):
            raise ValueError("Nonfinite weighted energy")
        squared_total = total * total
        collapsed = 10 * squared_total < weights.size * sum_squares
        return Estimate(energy, squared_total / sum_squares, collapsed)

    def _energy(self, b, weights, total, origin):
        # Leave a factor of two for rounding in the unnormalized sum.
        # This bound also limits the error from subnormal weights times huge 1/r.
        limit = np.finfo(float).max / (2 * weights.size)
        if b <= 2**53 and self._inverse.max() < limit / max(1, b):
            half_square = (b / 2) * b
            local = (b - 1) * self._inverse
            local -= half_square
            energy = float(np.dot(weights, local)) / total
            # Recompute if cancellation costs at least five bits.
            if abs(energy) > half_square / 32:
                return energy

        # Keep the stored radii, weights and signed sum at high precision.
        # Reserve all integer places of b**2 plus 50 fractional digits.
        with localcontext(Context()) as context:
            exponent = Decimal(b)
            context.prec = 2 * max(0, exponent.adjusted() + 1) + 50
            slope = 2 * (Decimal(self._a) - exponent)
            reference = Decimal(origin)
            half_square = exponent * exponent / 2
            numerator = denominator = Decimal(0)
            for radius in self._r:
                r = Decimal(radius)
                local = (exponent - 1) / r - half_square
                if not isfinite(float(local)):
                    raise ValueError("Nonfinite local energy")
                weight = (slope * (r - reference)).exp()
                numerator += weight * local
                denominator += weight
            return float(numerator / denominator)
