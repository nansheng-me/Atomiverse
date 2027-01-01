"""Imaginary-axis GW screening, simulated in frequency blocks on CPU."""

from decimal import ROUND_HALF_EVEN, Context, Decimal, DivisionByZero, InvalidOperation, Overflow, localcontext
from fractions import Fraction

import numpy as np


def _real_array(values):
    # Preserve individual integers even when a floating neighbor would promote
    # the entire sequence. Numeric arrays already have a fixed precision.
    data = np.asarray(values, dtype=object if isinstance(values, (list, tuple)) else None)
    if data.dtype.kind in "iuf":
        return data
    if data.dtype.kind == "O":
        for value in data.flat:
            if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.timedelta64)):
                continue
            if isinstance(value, (float, np.floating)) and np.isfinite(value):
                continue
            raise ValueError("expected finite real numbers")
        return data
    raise ValueError("energies, factors and frequencies must be real numbers")


def _decimal(value):
    if isinstance(value, (int, np.integer)):
        return Decimal(int(value))
    if isinstance(value, float):
        return Decimal(value)
    numerator, denominator = value.as_integer_ratio()
    # For denominator 2**k, the exact decimal coefficient is numerator * 5**k.
    # Cache it independently of the first frequency's working precision.
    with localcontext() as ctx:
        ctx.prec = numerator.bit_length() + denominator.bit_length()
        return Decimal(numerator) / denominator


@np.errstate(over="raise", invalid="raise", divide="raise")
def screen(energies, factors, frequencies, block_size):
    """Return dimensionless (I - Pi)^-1 - I in C order [frequency, P, Q].

    Supply occupied then virtual energies (Ha), real Coulomb-orthonormal
    factors [auxiliary, occupied, virtual] (sqrt(Ha)) and a nonempty vector
    of nonnegative imaginary-axis frequencies (Ha). A positive Python or
    NumPy integer block_size bounds the number of simultaneous solves.
    Booleans and durations raise ValueError. Strongly screened frequencies
    use a private decimal context. Integer and wider floating energies
    retain their precision until the gaps are converted to float64.
    Decimal updates retain integer and extended-precision floating
    factors. The returned array is float64.
    """
    if isinstance(block_size, np.integer) and block_size.dtype.kind in "iu":
        block_size = int(block_size)
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    levels, factors, frequencies = map(_real_array, (energies, factors, frequencies))
    if factors.ndim != 3 or not factors.size:
        raise ValueError("expected nonempty factors[auxiliary, occupied, virtual]")
    naux, nocc, nvir = factors.shape
    if levels.shape != (nocc + nvir,):
        raise ValueError("provide one energy per orbital, occupied first")
    if frequencies.ndim != 1 or not frequencies.size:
        raise ValueError("expected a nonempty frequency vector")

    if levels.dtype.kind in "iu":
        levels = levels.astype(object)
    elif levels.dtype.kind == "O":
        levels = np.array(
            [int(e) if isinstance(e, (int, np.integer)) else Fraction(*e.as_integer_ratio()) for e in levels],
            dtype=object,
        )
    else:
        levels = np.asarray_chkfinite(levels, dtype=np.result_type(levels, np.float64))
    gaps = np.asarray_chkfinite(levels[None, nocc:] - levels[:nocc, None], dtype=np.float64).ravel()
    if np.any(gaps <= 0):
        raise ValueError("all occupied-to-virtual gaps must be positive")

    columns = np.asarray_chkfinite(factors, dtype=np.float64, order="C").reshape(naux, -1)
    decimal_columns = None
    decimal = np.frompyfunc(_decimal, 1, 1)
    arithmetic = Context(prec=34, rounding=ROUND_HALF_EVEN, traps=[InvalidOperation, DivisionByZero, Overflow])
    identity = np.eye(naux)
    numerator = 2 * np.sqrt(gaps)
    result = np.empty((frequencies.size, naux, naux))
    for start in range(0, frequencies.size, block_size):
        block = slice(start, start + block_size)
        u = np.asarray_chkfinite(frequencies[block], dtype=np.float64)
        if np.any(u < 0):
            raise ValueError("imaginary-axis frequencies must be nonnegative")
        scales = numerator / np.hypot(u[:, None], gaps)
        weighted = columns * scales[:, None, :]
        gram = weighted @ weighted.swapaxes(-1, -2)
        # I + Gram has minimum eigenvalue at least one. Bound its condition
        # before solving directly, so a large mode cannot obscure the identity.
        bound = 1 + np.linalg.norm(gram, ord=np.inf, axis=(-2, -1))
        safe = bound * np.finfo(float).eps <= 2e-15
        stack = result[block]
        strong = np.flatnonzero(~safe)
        if safe.any():
            selected = safe if strong.size else slice(None)
            g = gram[selected]
            solved = np.linalg.solve(identity + g, -g)
            stack[selected] = (solved + solved.swapaxes(-1, -2)) * 0.5
        if not strong.size:
            continue
        left, sigma, _ = np.linalg.svd(weighted[strong], full_matrices=False)
        left *= (sigma / np.hypot(1, sigma))[:, None, :]
        stack[strong] = -(left @ left.swapaxes(-1, -2))
        # SVD errors scale with the largest singular value, even for weak modes.
        # At sigma_max = 8, one float64 spacing is already about 1.8e-15.
        # Budget extra decimal digits for the squared scale in the denominator.
        for f in np.flatnonzero(sigma[:, 0] > 8):
            with localcontext(arithmetic) as ctx:
                digits = decimal(sigma[f, 0]).adjusted() + 1
                ctx.prec += 2 * digits
                response = np.full((naux, naux), Decimal(0))
                if decimal_columns is None:
                    decimal_columns = decimal(factors.reshape(naux, -1))
                for x in (decimal_columns * decimal(scales[strong[f]])).T:
                    # Sherman-Morrison update of (I - Pi)^-1, storing only its correction.
                    v = x + response @ x
                    response -= np.outer(v, v) / (1 + x @ v)
                stack[strong[f]] = response
    return result
