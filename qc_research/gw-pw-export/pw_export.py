"""Probe-format plane-wave bands and CPU certification in atomic units."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np


class Certificate(NamedTuple):
    """Diagnostics in file band order, with dimensionless Gram errors."""

    energies_ha: np.ndarray
    norm_defects: np.ndarray
    max_overlap: float
    residuals_ha: np.ndarray


def _require_complete(values, *, real=False):
    """Inspect nested scalars before NumPy can discard masks, fields or imaginary parts."""
    # NumPy converts the whole flat iterator, regardless of its current position.
    if isinstance(values, np.flatiter):
        values = values.base
    # Check records before NumPy tries to reduce a structured mask to a boolean.
    if isinstance(values, (np.ndarray, np.generic)) and values.dtype.kind in "VmM":
        raise ValueError("records, datetimes and timedeltas cannot represent numeric scalars")
    if values is None or np.ma.is_masked(values):
        raise ValueError("expected complete, unmasked values")
    if isinstance(values, np.ndarray) and values.dtype.kind == "O":
        entries = values.flat
    elif isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        entries = values
    else:
        if real and np.iscomplexobj(values):
            raise ValueError("expected real values")
        return
    for entry in entries:
        _require_complete(entry, real=real)


def _modes(labels):
    _require_complete(labels)
    modes = np.asarray(labels)
    if modes.ndim != 2 or modes.shape[1] != 3 or not len(modes) or modes.dtype.kind not in "iu":
        raise ValueError("expected nonempty integer mode triples")
    # The probe uses signed integer indices. Keep the text table lossless in float64.
    if np.any(modes < -(2**31)) or np.any(modes >= 2**31):
        raise ValueError("mode outside signed 32-bit range")
    rows = list(map(tuple, modes.tolist()))
    if len(set(rows)) != len(rows):
        raise ValueError("duplicate mode")
    return rows


def _validate_columns(columns, mode_count):
    if columns.ndim != 2 or len(columns) != mode_count:
        raise ValueError("expected one coefficient row per mode")
    if not np.isfinite(columns).all():
        raise ValueError("nonfinite coefficients")


def _validate(volume, modes, energies, columns):
    if np.ndim(volume) != 0 or not 0 < volume < np.inf:
        raise ValueError("expected positive finite volume")
    _validate_columns(columns, len(modes))
    if energies.ndim != 1 or not 0 < energies.size <= len(modes) or columns.shape[1] != energies.size:
        raise ValueError("inconsistent band dimensions")
    if not np.isfinite(energies).all():
        raise ValueError("nonfinite energies")


def _band_array(values, dtype):
    """Convert complete band data to contiguous file precision."""
    _require_complete(values, real=dtype == np.float64)
    try:
        with np.errstate(over="raise"):
            return np.asarray(values, dtype=dtype, order="C")
    except (TypeError, OverflowError, FloatingPointError) as exc:
        raise ValueError("band data cannot be represented at file precision") from exc


def write_bands(stream, volume, modes, energies, columns):
    """Write positive finite float64 Ω in bohr³, real energies in Ha and N by B coefficients."""
    rows = _modes(modes)
    volume = _band_array(volume, np.float64)
    energies = _band_array(energies, np.float64)
    columns = _band_array(columns, np.complex128)
    _validate(volume, rows, energies, columns)
    stream.write(f"{volume:.17g} {energies.size} {len(rows)}\n")
    np.savetxt(stream, energies[None, :], fmt="%.17g")
    table = np.column_stack((rows, columns.view(np.float64)))
    np.savetxt(stream, table, fmt=["%d"] * 3 + ["%.17g"] * (2 * energies.size))


def read_bands(stream):
    """Read one probe record, preserving mode rows and paired band columns."""
    omega, bands, count = stream.readline().split()
    volume, bands, count = float(omega), int(bands), int(count)
    energies = np.array(stream.readline().split(), dtype=np.float64)
    if not 0 < bands <= count or energies.size != bands:
        raise ValueError("inconsistent band count")
    dtype = [("mode", np.int64, 3), ("pairs", np.float64, 2 * bands)]
    table = np.loadtxt(stream, dtype=dtype, ndmin=1, comments=None, converters={0: int, 1: int, 2: int})
    if len(table) != count:
        raise ValueError("inconsistent mode count")
    rows = _modes(table["mode"])
    columns = table["pairs"].copy().view(np.complex128)
    _validate(volume, rows, energies, columns)
    return volume, rows, energies, columns


def _two_sum(a, b):
    """Return a + b and its rounding error elementwise (Knuth's TwoSum)."""
    total = a + b
    recovered = total - a
    return total, (a - (total - recovered)) + (b - recovered)


class FrozenPW:
    """Orthorhombic cell and Hermitian local potential supplied independently of the bands."""

    def __init__(self, modes, lengths, kpoint, potential):
        """Take integer triples, lengths (bohr), Cartesian k (bohr⁻¹) and Fourier amplitudes (Ha)."""
        rows = _modes(modes)
        _require_complete(lengths)
        _require_complete(kpoint)
        lengths = np.asarray(lengths)
        kpoint = np.asarray(kpoint)
        for vector in (lengths, kpoint):
            if vector.shape != (3,) or np.iscomplexobj(vector) or not np.isfinite(vector).all():
                raise ValueError("expected three finite real components")
        if np.any(lengths <= 0):
            raise ValueError("cell lengths must be positive")
        self._index = {row: i for i, row in enumerate(rows)}
        with np.errstate(over="ignore", invalid="ignore"):
            self._volume = np.prod(lengths, dtype=np.float64)
            momenta = np.asarray(rows) * (2 * np.pi / lengths.astype(np.float64)) + kpoint
            kinetic = 0.5 * np.sum(momenta**2, axis=1)
        if not 0 < self._volume < np.inf or not np.isfinite(kinetic).all():
            raise ValueError("unrepresentable cell volume or kinetic energy")
        self._shifts = []
        constant = 0.0
        for q, amplitude in potential.items():
            if np.shape(q) != (3,) or np.asarray(q).dtype.kind not in "iu" or not np.isfinite(amplitude):
                raise ValueError("expected integer harmonics and finite amplitudes")
            x, y, z = map(int, q)
            if potential.get((-x, -y, -z), 0) != np.conj(amplitude):
                raise ValueError("potential must be Hermitian")
            if (x, y, z) == (0, 0, 0):
                constant = complex(amplitude).real
                continue
            source = np.array([self._index.get((gx - x, gy - y, gz - z), -1) for gx, gy, gz in rows])
            target = np.flatnonzero(source >= 0)
            self._shifts.append((target, source[target], complex(amplitude)))

        with np.errstate(over="ignore", invalid="ignore"):
            self._diagonal, self._roundoff = _two_sum(kinetic, constant)
        if not np.isfinite(self._diagonal).all():
            raise ValueError("unrepresentable Hamiltonian diagonal")

    def _action(self, columns, energies):
        # Retain small terms until after all cancellations in (H - ε)C.
        diagonal, error = _two_sum(self._diagonal[:, None], -energies)
        result = diagonal * columns
        correction = (self._roundoff[:, None] + error) * columns
        for target, source, amplitude in self._shifts:
            result[target], error = _two_sum(result[target], amplitude * columns[source])
            correction[target] += error
        return result + correction

    def apply(self, columns):
        """Apply the projected Hamiltonian to finite, unmasked numeric columns in basis order."""
        columns = _band_array(columns, np.complex128)
        _validate_columns(columns, len(self._index))
        return self._action(columns, 0.0)

    def certify(self, stream):
        """Read and check the unmodified eigenpairs. Raise ValueError on any failed check."""
        volume, rows, energies, columns = read_bands(stream)
        if volume != self._volume:
            raise ValueError("cell volume mismatch")
        if self._index.keys() != set(rows):
            raise ValueError("mode basis mismatch")
        ordered = np.empty_like(columns)
        ordered[[self._index[row] for row in rows]] = columns
        with np.errstate(over="ignore", invalid="ignore"):
            gram = ordered.conj().T @ ordered
            norms = np.abs(gram.diagonal() - 1)
            np.fill_diagonal(gram, 0)
            overlap = float(np.max(np.abs(gram)))
            residual = self._action(ordered, energies)
            residuals = np.linalg.norm(residual, axis=0)
        if not (np.isfinite(norms).all() and np.isfinite(overlap) and np.isfinite(residuals).all()):
            raise ValueError("nonfinite band diagnostics")
        if np.any(norms > 1e-8):
            raise ValueError(f"squared-norm defects {norms} exceed 1e-8")
        if overlap > 1e-8:
            raise ValueError(f"maximum overlap {overlap} exceeds 1e-8")
        if np.any(residuals >= 1e-7):
            raise ValueError(f"residuals {residuals} must be below 1e-7 Ha")
        return Certificate(energies, norms, overlap, residuals)
