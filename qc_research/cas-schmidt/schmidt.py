"""Schmidt truncation of fixed-spin-count active-space states on CPU."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from fractions import Fraction

import numpy as np
from scipy.linalg import svd


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.timedelta64))


def _spin_counts(sites):
    pairs = sites.count(3)
    return sites.count(1) + pairs, sites.count(2) + pairs


def schmidt(state: Mapping[tuple[int, ...], complex], cut: int, caps: Iterable[int]) -> tuple[int, list[float]]:
    """Return numerical rank and discarded squared norms for global bond caps.

    Each key orders sites (0 empty, 1 alpha, 2 beta, 3 double) with common
    total alpha and beta counts. Finite real or complex amplitudes are
    scaled before narrowing to double precision. The left side contains
    the first `cut` sites, with at least one site on each side. Rank counts normalized
    singular values above 1e-12. The tails include every singular value and
    follow the requested cap order.
    """
    if not isinstance(state, Mapping) or not state:
        raise ValueError("provide a nonempty mapping of occupation tuples to amplitudes")
    occupations, amplitudes = zip(*state.items(), strict=True)
    first = occupations[0]
    if not isinstance(first, tuple) or not _integer(cut) or not 0 < cut < len(first):
        raise ValueError("use occupation tuples and an interior integer cut")
    caps = tuple(caps)
    if any(not _integer(cap) or cap < 0 for cap in caps):
        raise ValueError("caps must be nonnegative integers")

    values = np.asarray(amplitudes)
    if values.ndim != 1 or values.dtype.kind not in "iufcO":
        raise ValueError("amplitudes must be real or complex scalars")
    if values.dtype == object:
        # Python integers can exceed even the floating-point exponent range.
        # Keep mixed components exact until their ratios are bounded by one.
        parts = []
        for value in amplitudes:
            if _integer(value):
                parts.extend((int(value), 0))
            elif isinstance(value, Fraction):
                # Fraction can retain NumPy integers whose cross products overflow.
                parts.extend((Fraction(int(value.numerator), int(value.denominator)), 0))
            elif isinstance(value, (float, complex, np.floating, np.complexfloating)) and np.isfinite(value):
                parts.extend(Fraction(*part.as_integer_ratio()) for part in (value.real, value.imag))
            else:
                raise ValueError("amplitudes must be finite real or complex scalars")
        components = np.asarray(parts, dtype=object)
        dtype = np.complex128
    else:
        # Promote narrow types, preserving extended precision through division.
        values = values.astype(np.result_type(values, np.float64), copy=False)
        components = values.view(values.real.dtype)
        dtype = np.complex128 if np.iscomplexobj(values) else np.float64
    scale = np.max(np.abs(components))
    if scale == 0 or (components.dtype != object and not np.isfinite(scale)):
        raise ValueError("amplitudes must be finite and cannot all be zero")
    # Divide real components directly, even for subnormal complex amplitudes.
    components /= scale
    values = components.astype(np.float64, copy=False).view(dtype)
    values /= np.linalg.norm(values)

    sectors = defaultdict(list)
    total = None
    for sites, value in zip(occupations, values, strict=True):
        if not isinstance(sites, tuple) or len(sites) != len(first):
            raise ValueError("occupation tuples must have equal lengths")
        if any(not _integer(site) or not 0 <= site <= 3 for site in sites):
            raise ValueError("occupations must be integers from 0 through 3")
        counts = _spin_counts(sites)
        if total is None:
            total = counts
        elif counts != total:
            raise ValueError("all occupations must have the same alpha and beta counts")
        if value != 0:
            left = sites[:cut]
            sectors[_spin_counts(left)].append((left, sites[cut:], value))

    spectra = []
    for entries in sectors.values():
        rows = {}
        columns = {}
        for left, right, _ in entries:
            rows.setdefault(left, len(rows))
            columns.setdefault(right, len(columns))
        block = np.zeros((len(rows), len(columns)), dtype=values.dtype, order="F")
        for left, right, value in entries:
            block[rows[left], columns[right]] = value
        spectra.append(svd(block, compute_uv=False, lapack_driver="gesvd", overwrite_a=True, check_finite=False))

    singular = np.concatenate(spectra)
    singular.sort()
    rank = int(np.count_nonzero(singular > 1e-12))
    # Accumulate smallest first so tiny tails survive even when 1 - retained rounds to zero.
    tails = np.empty(singular.size + 1)
    tails[-1] = 0
    np.cumsum(singular**2, out=tails[-2::-1])
    tails /= tails[0]
    return rank, [float(tails[min(int(cap), singular.size)]) for cap in caps]
