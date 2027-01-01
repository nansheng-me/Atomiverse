"""CPU contour deformation for the real diagonal two-level GW self-energy."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import roots_legendre


@dataclass(frozen=True)
class ContourTerms:
    """Contributions in Ha, with external orbital p on the last axis."""

    imaginary_axis: np.ndarray
    crossing: np.ndarray

    @property
    def sigma(self):
        """Real diagonal correlation self-energy in Ha."""
        return self.imaginary_axis + self.crossing


@lru_cache(maxsize=8)
def _quadrature(nodes, mode, edges):
    """Map each panel of u=(1+t)/2 to nu=mode*u/(1-u)."""
    t, weights = roots_legendre(nodes)
    bounds = np.asarray(edges)[:, None]
    half_width = np.diff(bounds, axis=0) / 2
    # Measure from each endpoint directly, even when u rounds to one.
    u = (bounds[:-1] + half_width * (1 + t)).ravel()
    complement = (1 - bounds[1:] + half_width * (1 - t)).ravel()
    du = (half_width * weights).ravel()
    # Combine the Jacobian and -Wc(i nu)/(pi R) before division.
    kernel = (2 / np.pi) * du / (u**2 + complement**2)
    return mode * u / complement, kernel


def contour(omega, nodes=64):
    """Evaluate both orbitals at real frequencies in Ha with Gauss-Legendre nodes per panel.

    The output shape is the frequency shape followed by (2,). Frequencies
    must be finite and real, including individual entries of object arrays.
    Complex entries or frequencies at most 1e-12 Ha from an active pole in
    input or working precision raise ValueError for the whole batch.
    """
    frequencies = np.asarray(omega)
    if np.iscomplexobj(frequencies):
        raise ValueError("expected real frequencies in Ha")
    pole_error = "within 1e-12 Ha of a self-energy pole"
    if not np.can_cast(frequencies.dtype, np.float64):
        # Compare ||omega| - 2| to exactly 10^-12 before rounding either operand.
        for entry in frequencies.flat:
            # Object batches can retain scalar arrays and hide complex entries.
            value = entry.item() if isinstance(entry, np.ndarray) and entry.ndim == 0 else entry
            if not np.isscalar(value) or np.iscomplexobj(value):
                raise ValueError("expected real frequencies in Ha")
            if hasattr(value, "as_integer_ratio"):
                try:
                    # Fractions can retain fixed-width NumPy integers that overflow below.
                    numerator, denominator = map(int, value.as_integer_ratio())
                except OverflowError as exc:
                    raise ValueError("expected finite frequencies in Ha") from exc
                if abs(abs(numerator) - 2 * denominator) * 10**12 <= denominator:
                    raise ValueError(pole_error)
    w = np.asarray_chkfinite(frequencies, dtype=np.float64)
    eps = np.array([-0.5, 0.5])
    sign = np.array([-1.0, 1.0])
    coupling = np.array([[1 / 8, 5 / 16], [5 / 16, -1 / 4]])
    gap = eps[1] - eps[0]
    mode = np.sqrt(gap**2 + 4 * gap * coupling[0, 1])
    residues = (2 * gap / mode) * coupling**2

    x = w[..., None] - eps
    signed = sign * x
    if np.any(np.abs(signed - mode) <= 1e-12):
        raise ValueError(pole_error)

    # Resolve the Lorentzian width |x| at either end of the compact grid.
    # At x=0 the integral vanishes by symmetry, so no refinement is needed.
    width = np.abs(x)
    smallest = np.min(width, where=width > 0, initial=mode)
    largest = np.max(width, initial=mode)
    edges = [0.0, 1.0]
    cut = 0.25
    while cut * mode > smallest:
        edges.append(cut)
        cut /= 4
    cut = 0.25
    while cut * largest > mode and 1 - cut < 1:
        edges.append(1 - cut)
        cut /= 4
    nu, kernel = _quadrature(nodes, mode, tuple(sorted(edges)))
    # For large |x|, take 1/x outside the sum and square only nu/x.
    scale = np.maximum(width, 1.0)
    scaled_x = x / scale
    denominator = scaled_x[..., None] ** 2 + (nu / scale[..., None]) ** 2
    integral = (scaled_x / scale) * np.sum(kernel / denominator, axis=-1)

    # An uncrossed pole of Wc need not be a pole of the self-energy.
    crossed = signed > 0
    y = x[crossed]
    correction = np.zeros_like(x)
    correction[crossed] = 2 * mode / (y - mode) / (y + mode)
    correction[x == 0] = -1 / mode
    return ContourTerms(integral @ residues.T, (sign * correction) @ residues.T)
