"""Infer the field-frame Zeeman metric of an isolated spin-half doublet."""

from dataclasses import dataclass

import numpy as np

_DESIGN_RCOND = 1e-12
_EIGENVALUE_RTOL = 1e-12


@dataclass(frozen=True)
class ZeemanFit:
    """Fit diagnostics and principal subspaces in ascending squared-magnitude order."""

    metric: np.ndarray
    rank: int
    singular_values: np.ndarray
    residual: np.ndarray
    magnitudes: np.ndarray
    projectors: tuple[np.ndarray, ...]
    sign_ambiguity: str = (
        "Splittings fix G = g.T @ g, including its off-diagonal signs. "
        "Principal g signs, the determinant sign for nonsingular g and the sense of each axis are unobservable."
    )


def _real_array(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real numeric data")
    return np.asarray_chkfinite(array, dtype=np.float64, order="C")


def _design(rows, scale):
    unit = rows / scale
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    x, y, z = unit.T
    return np.column_stack((x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z))


def fit_g_tensor(directions, splittings, b):
    """Fit G from (m, 3) field directions and m nonnegative gaps in the same energy units as scalar b.

    Directions need not be normalized. Return a ZeemanFit with dimensionless
    residuals (predicted minus observed squared gap ratios) and one projector
    per resolved eigenspace. Raise ValueError for unrepresentable squared
    ratios, invalid data, deficient or ill-conditioned directional coverage
    or a materially indefinite metric.
    """
    rows = _real_array(directions, "directions")
    gaps = _real_array(splittings, "splittings")
    energy = _real_array(b, "b")
    if rows.ndim != 2 or rows.shape[1] != 3:
        raise ValueError("directions must have shape (m, 3)")
    if gaps.shape != (len(rows),) or (gaps < 0).any():
        raise ValueError("provide one nonnegative splitting per direction")
    if energy.ndim != 0 or energy <= 0:
        raise ValueError("b must be a positive scalar energy")

    # Scale first so finite, nonzero rows survive squaring at either exponent limit.
    scale = np.max(np.abs(rows), axis=1, keepdims=True)
    if (scale == 0).any():
        raise ValueError("directions must be nonzero")
    design = _design(rows, scale)
    with np.errstate(over="ignore", under="ignore"):
        q = np.square(gaps / energy)
    if not np.isfinite(q).all() or ((gaps > 0) & (q == 0)).any():
        raise ValueError("squared gap ratios outside float64 range")

    coefficients, _, rank, singular = np.linalg.lstsq(design, q, rcond=_DESIGN_RCOND)
    if rank != 6:
        raise ValueError(f"direction design has rank {rank}, need rank 6")
    # Screen for roundoff amplification at the stricter of the two spectral thresholds.
    amplification = np.finfo(float).eps * (singular[0] / singular[-1])
    if amplification >= _EIGENVALUE_RTOL:
        raise ValueError("direction design is too ill-conditioned to resolve the metric spectrum")
    if not np.isfinite(coefficients).all():
        raise ValueError("metric exceeds float64 range")

    # Conditioning alone cannot bound absolute errors in individual coefficients.
    # Refine every accepted fit, recomputing both sides before subtraction.
    residual = np.square(gaps.astype(np.longdouble) / energy)
    residual -= _design(rows.astype(np.longdouble), scale) @ coefficients
    with np.errstate(over="ignore"):
        rhs = np.asarray_chkfinite(residual, dtype=np.float64)
        correction, *_ = np.linalg.lstsq(design, rhs, rcond=_DESIGN_RCOND)
        coefficients += correction
    if not np.isfinite(coefficients).all():
        raise ValueError("refined metric exceeds float64 range")

    xx, yy, zz, xy, xz, yz = coefficients
    metric = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    values, axes = np.linalg.eigh(metric)
    if not np.isfinite(values).all():
        raise ValueError("metric eigenvalues exceed float64 range")
    limit = max(1.0, np.max(np.abs(values)))
    zero_tol = _EIGENVALUE_RTOL * limit
    if values[0] < -zero_tol:
        raise ValueError("inferred metric must be positive semidefinite")

    projectors = []
    start = 0
    for stop in range(1, 4):
        if stop == 3 or values[stop] - values[start] > 1e-10 * limit:
            basis = axes[:, start:stop]
            projectors.append(basis @ basis.T)
            start = stop
    values[np.abs(values) <= zero_tol] = 0
    return ZeemanFit(metric, int(rank), singular, design @ coefficients - q, np.sqrt(values), tuple(projectors))
