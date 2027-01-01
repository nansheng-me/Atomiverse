"""Retarded scalar dielectric response with the exp(-i omega t) convention."""

import math
import warnings
from dataclasses import dataclass, fields
from itertools import pairwise
from numbers import Real

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import minimize_scalar


def _finite_scalar(value):
    return isinstance(value, Real) and math.isfinite(value)


@dataclass(frozen=True, slots=True)
class Lorentz:
    """One oscillator. Strength has squared frequency units and background is dimensionless."""

    background: float
    natural: float
    damping: float
    strength: float

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if not _finite_scalar(value) or value <= 0:
                raise ValueError("oscillator parameters must be positive finite real scalars")
            object.__setattr__(self, field.name, float(value))

    def epsilon(self, omega):
        """Return complex permittivity at a real angular frequency or array of frequencies."""
        # QUADPACK calls with Python floats. Avoid an array for each sample.
        if isinstance(omega, Real):
            if not math.isfinite(omega):
                raise ValueError("frequency must be finite")
            omega = float(omega)
        else:
            if np.iscomplexobj(omega):
                raise ValueError("frequencies must be real")
            omega = np.asarray_chkfinite(omega, dtype=np.float64)
        detuning = (self.natural - omega) * (self.natural + omega)
        return self.background + self.strength / (detuning - 1j * self.damping * omega)

    def response(self, omega):
        """Return (complex permittivity, longitudinal loss) with the input probe shape."""
        epsilon = self.epsilon(omega)
        return epsilon, -(1 / epsilon).imag


def kk_real(imaginary, omega, background, radius):
    """Return Re epsilon and its estimated error for a resolved single-peak spectrum."""
    if not _finite_scalar(background) or background <= 0:
        raise ValueError("background must be positive and finite")
    if not (_finite_scalar(omega) and _finite_scalar(radius) and abs(float(omega)) < radius):
        raise ValueError("finite probe must lie strictly inside the finite integration radius")

    omega, radius, background = float(omega), float(radius), float(background)

    # Locate the absorption scale independently of the principal-value pole.
    scales = [radius]
    peak_scale = radius
    height = abs(imaginary(radius))
    for factor in (0.5, 2.0):
        while 0 < (trial := factor * peak_scale) < math.inf:
            candidate = abs(imaginary(trial))
            if not candidate > height:
                break
            peak_scale, height = trial, candidate
            scales.append(trial)

    # Merge adjacent bands near the pole so it never lands on an endpoint.
    if abs(omega) > 0.75 * max(scales):
        scales.append(2 * radius)
    edges = sorted(sign * s for s in scales if not 0.75 * s < abs(omega) < 1.5 * s for sign in (-1, 1))

    # A single endpoint hit can still miss a narrow line. Check both flanks
    # of each signed peak against a separate search within its octave.
    peak = minimize_scalar(lambda u: -abs(imaginary(peak_scale * float(u))), bounds=(0.5, 2.0))
    peak_frequency = peak_scale * peak.x
    half_height = 0.5 * max(height, -peak.fun)
    sampled = set()

    # With x = scale * u, dx/(x - omega) = du/(u - omega/scale).
    def spectrum(u, scale):
        x = scale * u
        absorption = imaginary(x)
        if abs(absorption) >= half_height:
            sampled.add((x > 0, abs(x) > peak_frequency))
        return absorption

    def regular(u, scale):
        return spectrum(u, scale) / (u - omega / scale)

    options = {"epsabs": 1e-11, "epsrel": 1e-11, "limit": 200}
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        pieces = []
        for left, right in pairwise(edges):
            scale = max(abs(left), abs(right))
            bounds = (left / scale, right / scale)
            if left < omega < right:
                pieces.append(quad(spectrum, *bounds, args=(scale,), weight="cauchy", wvar=omega / scale, **options))
            else:
                pieces.append(quad(regular, *bounds, args=(scale,), **options))
        pieces.append(quad(regular, -math.inf, -1, args=(edges[-1],), **options))
        pieces.append(quad(regular, 1, math.inf, args=(edges[-1],), **options))
    value = background + math.fsum(v for v, _ in pieces) / math.pi
    error = math.fsum(e for _, e in pieces) / math.pi
    if not math.isfinite(value) or not math.isfinite(error) or error > 1e-10:
        raise ArithmeticError(f"unreliable KK reconstruction at {omega}, value={value}, estimated error={error}")
    if not peak.success or not half_height > 0 or len(sampled) != 4:
        raise ArithmeticError("unresolved absorption peak")
    return value, error
