"""Ordered CPU evaluation of a real diagonal GW pole sum."""

import numpy as np


def _real_input(value):
    array = np.asarray(value)
    if array.dtype.kind not in "biuf":
        raise ValueError("frequency, energies and residues must be real")
    # A mixed sequence can infer FP64 and lose low integer bits. Read its
    # original elements into a type that can represent every 64-bit integer.
    if array.ndim and array.dtype == np.float64 and not isinstance(value, np.ndarray):
        return np.asarray_chkfinite(value, dtype=np.longdouble)
    return np.asarray_chkfinite(array)


def ordered_sigma(omega, energies, residues, *, dtype=np.float64, accumulator=None):
    """Return Σc in Ha per row, rounding each term and each ordered addition.

    Energies (Ha) and nonnegative residues (Ha²) share a final pole axis.
    Frequency (Ha) broadcasts over the leading axes. Inputs round directly
    to FP32 or FP64 for term arithmetic. Accumulation may widen to FP64.
    Active poles within 1e-12 Ha before or after rounding raise ValueError.
    """
    dtype = np.dtype(dtype)
    accumulator = dtype if accumulator is None else np.dtype(accumulator)
    if dtype not in (np.float32, np.float64) or accumulator not in (dtype, np.float64):
        raise ValueError("use FP32 or FP64 terms with equal or wider accumulation")

    w, e, r = map(_real_input, (omega, energies, residues))
    if e.ndim == 0 or e.shape != r.shape or not e.shape[-1] or np.any(r < 0):
        raise ValueError("expected matching pole arrays with nonnegative residues")
    w = np.broadcast_to(w, e.shape[:-1])[..., None]
    active = r > 0
    if not active.all():
        # Ignore even inactive energies outside the term dtype's range.
        e = np.where(active, e, 0)
        w = np.where(active.any(axis=-1, keepdims=True), w, 0)
    # FP64 can merge adjacent large integers even when they straddle an FP32 midpoint.
    source = np.result_type(w, e, np.float64)
    if any(a.dtype.kind in "iu" and a.itemsize == 8 for a in (w, e)):
        source = np.dtype(np.longdouble)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        # Check both distances, reusing the denominator when the precisions agree.
        for precision in dict.fromkeys((source, dtype)):
            den = np.subtract(w, e, dtype=precision, order="C")
            if np.any(active & (np.abs(den) <= precision.type("1e-12"))):
                raise ValueError("frequency within 1e-12 Ha of an active pole")
        den[~active] = 1
        np.divide(r, den, dtype=dtype, out=den)
        out = den if accumulator == dtype else None
        partial = np.add.accumulate(den, axis=-1, dtype=accumulator, out=out)
    return partial[..., -1].copy()
