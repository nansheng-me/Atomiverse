"""CPU orbital stability for two noninteracting electrons in one spatial orbital."""

from fractions import Fraction
from numbers import Integral
from typing import NamedTuple

import numpy as np


class Curvature(NamedTuple):
    """External-axis slopes (Ha/rad), Hessian and sorted spectrum (Ha/rad²), and classification."""

    slopes: np.ndarray
    hessian: np.ndarray
    spectrum: np.ndarray
    diagnosis: str


def diagnose(h, frame) -> Curvature:
    """Probe a real symmetric one-body h (Ha) in a complete orthonormal frame [occupied, external...]."""
    # Keep each entry in its original precision until the diagonal is centered.
    # A single floating coupling can make NumPy round every integer to float64.
    h = np.array(h, dtype=object)
    frame = np.asarray(frame)
    if h.ndim != 2 or not h.size or h.shape[0] != h.shape[1] or frame.shape != h.shape:
        raise ValueError("h and frame must be nonempty square matrices of the same shape")
    if frame.dtype.kind not in "iuf":
        raise ValueError("h and frame must be real numeric matrices")
    frame = np.ascontiguousarray(frame, dtype=np.float64)
    if not np.isfinite(frame).all():
        raise ValueError("h and frame must be finite")

    coefficients = np.empty(h.shape, dtype=object)
    for index, value in np.ndenumerate(h):
        if isinstance(value, Integral) and not isinstance(value, bool):
            coefficients[index] = int(value)
        elif isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                raise ValueError("h and frame must be finite")
            coefficients[index] = Fraction(*value.as_integer_ratio())
        else:
            raise ValueError("h and frame must be real numeric matrices")
    if not np.array_equal(coefficients, coefficients.T) and np.any(abs(coefficients - coefficients.T) > 1e-12):
        raise ValueError("h must be symmetric")
    gram = frame.T @ frame
    if not np.allclose(gram, np.eye(len(h)), rtol=0, atol=1e-12):
        raise ValueError("frame columns must be orthonormal")

    # Contract both triangles before rounding.
    c = np.vectorize(Fraction, otypes=[object])(frame[:, 0])
    hc = (coefficients @ c + c @ coefficients) / 2
    energy = (c @ hc) / (c @ c)
    external = frame[:, 1:]
    slopes = 4 * (external.T @ np.asarray(hc - energy * c, dtype=np.float64))

    # Subtract the exact occupied energy before converting the diagonal.
    gaps = coefficients.diagonal() - energy
    limits = np.finfo(np.longdouble)
    for i, gap in enumerate(gaps):
        # The ratio can be near unity even when neither integer fits in longdouble.
        # Round once at the gap's binary spacing, bounded below by the subnormal spacing.
        exponent = gap.numerator.bit_length() - gap.denominator.bit_length()
        if abs(gap) < Fraction(2) ** exponent:
            exponent -= 1
        shift = max(exponent, limits.minexp) - limits.nmant
        significand = round(gap / (Fraction(2) ** shift))
        h[i, i] = np.ldexp(np.longdouble(significand), shift)
    centered = h.astype(np.longdouble, order="C")

    # Polarizing q(d) = 4(dᵀBd - a) gives 4B_ij for i != j. Adding
    # and subtracting the diagonal terms can erase a small coupling.
    # Keep the projection and the column norms at the same extended precision
    # until after division, since a large gap amplifies norm roundoff.
    directions = external.astype(np.longdouble)
    block = directions.T @ centered @ directions
    hessian = 0.5 * (block + block.T)
    np.fill_diagonal(hessian, hessian.diagonal() / np.sum(directions**2, axis=0))
    hessian = np.asarray(4 * hessian, dtype=np.float64)
    spectrum = np.linalg.eigvalsh(hessian)
    if not np.isfinite(slopes).all() or not np.isfinite(spectrum).all():
        raise ValueError("nonfinite orbital derivatives")

    soft = 1e-4
    if not spectrum.size:
        diagnosis = "no rotations"
    elif np.linalg.norm(slopes) > 1e-10:
        diagnosis = "nonstationary"
    elif spectrum[0] > soft:
        diagnosis = "minimum"
    elif spectrum[-1] < -soft:
        diagnosis = "maximum"
    elif spectrum[0] < -soft and spectrum[-1] > soft:
        diagnosis = "saddle"
    else:
        diagnosis = "soft"
    return Curvature(slopes, hessian, spectrum, diagnosis)
