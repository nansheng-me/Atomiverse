"""Complete physical spectrum of a real diagonal Dyson equation, in Hartree."""

from dataclasses import dataclass
from heapq import nlargest
from math import inf, nextafter, sqrt
from operator import attrgetter
from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq

ATOL = 1e-10


class Peak(NamedTuple):
    energy: float | None
    weight: float


@dataclass(frozen=True)
class Spectrum:
    """Energy-ordered peaks and raw moments M0, M1, M2 in 1, Ha, Ha²."""

    peaks: tuple[Peak, ...]
    moments: tuple[float, float, float]
    strongest: Peak
    runner_up: Peak
    gap: float
    reasons: tuple[str, ...]

    @property
    def ambiguous(self) -> bool:
        return bool(self.reasons)

    @property
    def selected(self) -> Peak | None:
        """Unique quasiparticle, absent for a valid ambiguous spectrum."""
        return None if self.ambiguous else self.strongest


def _real(values):
    values = np.asarray(values)
    if np.iscomplexobj(values) or (values.dtype == object and any(map(np.iscomplexobj, values.flat))):
        raise ValueError("expected real values")
    return np.asarray_chkfinite(values, dtype=np.float64)


class Dyson:
    """One static energy h (Ha), real poles (Ha) and positive spectral mass (Ha²)."""

    def __init__(self, h, poles, residues):
        h, e, w = map(_real, (h, poles, residues))
        if h.ndim or e.shape != w.shape or e.ndim == 0:
            raise ValueError("expected scalar h and matching pole and residue arrays")
        if np.any(w < 0):
            raise ValueError("negative residue")
        self._h = float(h)
        active = w > 0
        self._e, indices = np.unique(e[active], return_inverse=True)
        self._w = np.bincount(indices, weights=w[active]).astype(float, copy=False)
        self._total = float(self._w.sum())
        if not np.isfinite(self._total):
            raise ValueError("nonfinite total residue")

    def _scaled(self, x, i, e, h):
        """Multiply F by distance to the nearer adjacent pole, including its limit."""
        w = self._w
        left = x - e[i - 1] if i else inf
        right = e[i] - x if i < e.size else inf
        if left == 0:
            return -w[i - 1]
        if right == 0:
            return w[i]
        distance = min(left, right)
        return (x - h) * distance - w @ (distance / (x - e))

    def solve(self) -> Spectrum:
        """Find one interlacing root per interval on CPU, including both tails."""
        return self._spectrum(*self._roots())

    def assess(self, energies, weights=None) -> Spectrum:
        """Validate external peaks against the derivative at both supplied and solved energies."""
        x = _real(energies)
        self._check_energies(x)
        z = np.array([self._weight(energy - self._e) for energy in x])
        raw = z if weights is None else _real(weights)
        return self._spectrum(x, raw, z)

    def _roots(self):
        e, h = self._e, self._h
        if not e.size:
            return np.array([h]), np.array([1.0])
        radius = sqrt(self._total)
        x = np.empty(e.size + 1)
        z = np.empty_like(x)
        for i in range(x.size):
            # Round the tails outward in Brent's coordinates. Rounding before
            # shifting can put the bound back inside the root at resonance.
            if i == 0:
                origin = e[0]
                lo, hi = nextafter(min(0, h - origin) - radius, -inf), 0.0
            elif i == e.size:
                origin = e[-1]
                lo, hi = 0.0, nextafter(max(0, h - origin) + radius, inf)
            else:
                left, right = e[i - 1], e[i]
                mid = left / 2 + right / 2
                origin = left if self._scaled(mid, i, e, h) >= 0 else right
                lo, hi = left - origin, right - origin
            shifted = e - origin
            args = i, shifted, h - origin
            # The sum and dot product can round differently for many poles.
            if i == 0 and self._scaled(lo, *args) > 0:
                lo *= 2
            if i == e.size and self._scaled(hi, *args) < 0:
                hi *= 2
            offset = brentq(
                self._scaled,
                lo,
                hi,
                args=args,
                xtol=nextafter(0.0, 1.0),
                rtol=4 * np.finfo(float).eps,
                maxiter=150,
            )
            z[i] = self._weight(offset - shifted)
            x[i] = origin + offset
        self._check_energies(x)
        return x, z

    def _weight(self, delta):
        """Reciprocal derivative from signed distances to the poles."""
        return 1 / (1 + (self._w / delta / delta).sum())

    def _check_energies(self, x):
        e = self._e
        if x.shape != (e.size + 1,):
            raise ValueError("expected one root per interval")
        if np.any(x[:-1] >= e) or np.any(x[1:] <= e):
            raise ValueError("unresolved roots must strictly interlace poles")
        for energy in x:
            residual = energy - self._h - (self._w / (energy - e)).sum()
            if not np.isfinite(residual) or abs(residual) > 1e-9:
                raise ValueError("Dyson residual exceeds 1e-9 Ha")

    def _spectrum(self, x, raw, candidate_z=None):
        if raw.shape != x.shape or not np.all(np.isfinite(raw) & (raw > 0)):
            raise ValueError("expected one positive weight per root")
        moments = float(raw.sum()), float(raw @ x), float(raw @ (x * x))
        expected = 1.0, self._h, self._h * self._h + self._total
        for k, (actual, target) in enumerate(zip(moments, expected, strict=True)):
            if not np.isfinite(actual) or abs(actual - target) > ATOL:
                raise ValueError(f"M{k} sum rule violated")
        if candidate_z is not None:
            if not np.all(np.abs(raw - candidate_z) <= ATOL):
                raise ValueError("weight disagrees with Dyson derivative")
            # A small absolute residual can still displace a peak by a large
            # fraction of its distance to the nearest pole.
            _, refined = self._roots()
            if not np.all(np.abs(raw - refined) <= ATOL):
                raise ValueError("weight disagrees with Dyson derivative at refined root")

        peaks = tuple(map(Peak, x.tolist(), raw.tolist()))
        top = nlargest(2, peaks, key=attrgetter("weight"))
        first = top[0]
        second = top[1] if len(top) > 1 else Peak(None, 0.0)
        gap = first.weight - second.weight
        reasons = []
        if first.weight <= 0.50 + ATOL:
            reasons.append("no_majority")
        if gap <= 0.05 + ATOL:
            reasons.append("small_lead")
        return Spectrum(peaks, moments, first, second, gap, tuple(reasons))
