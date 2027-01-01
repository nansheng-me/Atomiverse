"""Nonresonant Placzek invariants from real polarizability derivatives on CPU."""

from fractions import Fraction

import numpy as np


def _contains_temporal_array(value):
    if isinstance(value, (list, tuple)):
        return any(_contains_temporal_array(item) for item in value)
    return isinstance(value, np.ndarray) and value.dtype.kind in "mM"


def raman_invariants(tensors):
    """Return (a, a², γ²) for symmetric mode derivatives dα/dQ of shape (..., 3, 3).

    Each float64 result preserves the leading axes. The signed mean a has the
    input units and the two squares have those units squared. Raise ValueError
    for invalid shapes, nonreal or nonfinite entries, dates, durations, or asymmetry above 1e-12.
    Integer pairs must match exactly. Both entries contribute for accepted pairs.
    Nested lists and tuples preserve integers even alongside floating-point values.
    """
    # Inferring a common dtype for mixed sequences can round integers before validation.
    sequence = isinstance(tensors, (list, tuple))
    # Object conversion turns nanosecond dates and durations in nested arrays into integers.
    if sequence and _contains_temporal_array(tensors):
        raise ValueError("Mode derivatives must be real numeric tensors")
    tensors = np.asarray(tensors, dtype=object if sequence else None)
    if tensors.shape[-2:] != (3, 3):
        raise ValueError("Expected mode derivatives of shape (..., 3, 3)")
    if sequence:
        for index, value in enumerate(tensors.flat):
            if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.timedelta64)):
                tensors.flat[index] = int(value)
            elif isinstance(value, (float, np.floating)):
                if not np.isfinite(value):
                    raise ValueError("Mode derivatives must be finite")
                tensors.flat[index] = Fraction(*value.as_integer_ratio())
            else:
                raise ValueError("Mode derivatives must be real numeric tensors")
    elif tensors.dtype.kind == "f":
        tensors = tensors.astype(np.result_type(tensors, np.float64), copy=False)
        if not np.isfinite(tensors).all():
            raise ValueError("Mode derivatives must be finite")
    elif tensors.dtype.kind not in "iu":
        raise ValueError("Mode derivatives must be real numeric tensors")

    integer = tensors.dtype.kind in "iu"
    diagonal = tensors.diagonal(axis1=-2, axis2=-1)
    if integer or sequence:
        # Python arithmetic preserves unit gaps beyond 2**53 and cannot wrap.
        diagonal = diagonal.astype(object, copy=False)
        trace = diagonal.sum(axis=-1)
    else:
        # Neumaier summation retains small terms when large entries cancel.
        trace, y, z = np.moveaxis(diagonal, -1, 0)
        correction = 0.0
        for term in (y, z):
            total = trace + term
            correction += np.where(np.abs(trace) >= np.abs(term), (trace - total) + term, (term - total) + trace)
            trace = total
        trace = trace + correction
    mean = np.asarray(trace / 3, dtype=np.float64)

    i, j = np.triu_indices(3, 1)
    upper, lower = tensors[..., i, j], tensors[..., j, i]
    if integer:
        asymmetric = upper != lower
    else:
        tolerance = 1e-12
        difference = abs(upper - lower)
        asymmetric = difference > tolerance
        # Subtraction can round a larger gap down to the inclusive limit.
        if not sequence:
            for offset in np.flatnonzero(difference == tolerance):
                x, y = (Fraction(*pair.flat[offset].as_integer_ratio()) for pair in (upper, lower))
                asymmetric.flat[offset] = abs(x - y) > tolerance
    if np.any(asymmetric):
        raise ValueError("Mode derivatives must be symmetric within 1e-12")

    components = np.asarray((diagonal[..., i] - diagonal[..., j], upper, lower), dtype=np.float64)
    # With largest component m, m² <= 2γ² <= 21m². Keep subnormal
    # sums and possible overflow out of the float64 reduction.
    magnitude = abs(components).max(axis=(0, -1))
    limits = np.finfo(np.float64)
    extreme = (magnitude >= np.sqrt(limits.max / 21)) | ((magnitude > 0) & (magnitude <= np.sqrt(2 * limits.tiny)))
    # A rounded trace can push a finite isotropic square over the limit.
    extreme |= abs(mean) >= np.sqrt(limits.max)
    square = np.empty_like(mean)
    np.square(mean, out=square, where=~extreme)
    gamma2 = np.empty_like(mean)
    gaps, upper, lower = components[:, ~extreme]
    gamma2[~extreme] = 0.5 * np.sum(gaps**2 + 3 * (upper**2 + lower**2), axis=-1)

    # Use the original entries for exact 3||T||² - tr(T)², rounding only once.
    for offset in np.flatnonzero(extreme):
        index = np.unravel_index(offset, gamma2.shape)
        entries = [Fraction(*v.as_integer_ratio()) for v in tensors[index].flat]
        exact_trace = sum(entries[::4])
        exact_mean = exact_trace / 3
        mean[index] = float(exact_mean)
        twice = 3 * sum(v * v for v in entries) - exact_trace**2
        for output, value in ((square, exact_mean**2), (gamma2, twice / 2)):
            try:
                output[index] = float(value)
            except OverflowError:
                output[index] = np.inf
    return mean[()], square[()], gamma2[()]
