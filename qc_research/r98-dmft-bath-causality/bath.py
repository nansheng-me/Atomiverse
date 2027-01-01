"""Finite-grid Pick test for matrix bath hybridizations on the CPU."""

from fractions import Fraction

import numpy as np

_CUTOFF = -1e-12


def pick_matrix(z, delta):
    """Return the dimensionless Pick matrix in (frequency, orbital) order."""
    z = np.asarray(z, dtype=np.complex128)
    delta = np.asarray(delta, dtype=np.complex128)
    if z.ndim != 1 or not z.size or not np.isfinite(z).all() or np.any(z.real != 0) or np.any(z.imag <= 0):
        raise ValueError("expected a nonempty vector of positive imaginary nodes")
    if (
        delta.ndim != 3
        or delta.shape[0] != z.size
        or not delta.shape[1]
        or delta.shape[1] != delta.shape[2]
        or not np.isfinite(delta).all()
    ):
        raise ValueError("expected finite samples of shape (len(z), m, m) with m > 0")

    real, imag = _pick_parts(z.imag, delta.real, delta.imag)
    return real + 1j * imag


def _pick_parts(omega, real, imag):
    """Assemble both components in the precision of the supplied arrays."""
    # Divide by iD as (Im numerator, -Re numerator) / D. A rounded
    # reciprocal in complex division can change the sign of a small mode.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        denominator = (omega[:, None] + omega[None, :])[:, None, :, None]
        # Broadcast into (i, orbital, j, orbital) before flattening.
        re = -(imag.transpose(2, 0, 1)[None] + imag[:, :, None, :]) / denominator
        im = (real[:, :, None, :] - real.transpose(2, 0, 1)[None]) / denominator
    size = omega.size * real.shape[1]
    return re.reshape(size, size), im.reshape(size, size)


def _below_cutoff_exact(z, delta):
    """Test for a negative direction of K - cutoff I in exact arithmetic."""
    rational = np.vectorize(Fraction, otypes=[object])
    real, imag = _pick_parts(rational(z.imag), rational(delta.real), rational(delta.imag))
    # The real representation has the same eigenvalues, each repeated twice.
    shifted = np.block([[real, -imag], [imag, real]])
    shifted[np.diag_indices_from(shifted)] -= Fraction(_CUTOFF)
    while shifted.size:
        pivot = shifted[0, 0]
        column = shifted[1:, 0]
        shifted = shifted[1:, 1:]
        if pivot < 0 or (pivot == 0 and column.any()):
            return True
        if pivot > 0:
            shifted = shifted - np.outer(column / pivot, column)
    return False


def check_bath(z, delta):
    """Return the ascending Pick spectrum and a violation flag for eV inputs.

    Near -1e-12 the flag uses refined differences from the samples and can
    distinguish a violation even when the reported minimum rounds to -1e-12.
    """
    matrix = pick_matrix(z, delta)
    if not np.isfinite(matrix).all() or not np.array_equal(matrix, matrix.conj().T):
        raise ArithmeticError("expected a finite Hermitian Pick matrix")
    spectrum, vectors = np.linalg.eigh(matrix)
    if not np.isfinite(spectrum).all():
        raise ArithmeticError("nonfinite Pick spectrum")

    # Roundoff controls the precision of the calculation, never the cutoff.
    scale = max(abs(spectrum[0]), abs(spectrum[-1]))
    guard = 8 * spectrum.size
    eps = np.finfo(float).eps
    if abs(spectrum[0] - _CUTOFF) <= guard * eps * scale:
        # Refining the rounded matrix alone cannot recover lost sample differences.
        z = np.asarray(z, dtype=np.complex128)
        delta = np.asarray(delta, dtype=np.complex128)
        real, imag = _pick_parts(
            z.imag.astype(np.longdouble), delta.real.astype(np.longdouble), delta.imag.astype(np.longdouble)
        )
        refined = real + 1j * imag
        # Resolve the whole low cluster together, including degenerate modes.
        count = np.searchsorted(spectrum, spectrum[0] + np.sqrt(eps) * scale, side="right")
        basis = vectors[:, :count].astype(np.clongdouble)
        projected = basis.conj().T @ (refined @ basis - _CUTOFF * basis)
        projected = (projected + projected.conj().T) / 2
        offsets = np.linalg.eigvalsh(projected.astype(np.complex128))
        if not np.isfinite(offsets).all():
            raise ArithmeticError("nonfinite projected Pick spectrum")
        spectrum[:count] = offsets + _CUTOFF
        if count < spectrum.size and spectrum[count - 1] > spectrum[count]:
            spectrum.sort()
        error = np.finfo(np.longdouble).eps * scale + eps * np.max(np.abs(offsets))
        if abs(offsets[0]) <= guard * error:
            return spectrum, _below_cutoff_exact(z, delta)
        return spectrum, bool(offsets[0] < 0)
    return spectrum, bool(spectrum[0] < _CUTOFF)
