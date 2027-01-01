"""Real MP2 contributions on the CPU, in Hartree."""

from fractions import Fraction

import numpy as np


def stable_quotient(v, w, d):
    """Return v*w/d in Ha for broadcastable float64 operands in Ha.

    Reject non-binary64 types, nonfinite inputs, zero gaps and rounded
    overflow. The fresh ndarray preserves the broadcast shape up to NumPy's
    maximum rank, including a zero-dimensional result for scalar inputs.
    """
    operands = tuple(np.asarray(x) for x in (v, w, d))
    # Bound the product by 2**(±680) and the quotient by 2**(±1020)
    # when all three magnitudes are between 2**-340 and 2**340.
    direct = True
    for index, x in enumerate(operands):
        if x.dtype != np.float64:
            raise TypeError("Use real float64 operands")
        magnitude = np.abs(x)
        largest = magnitude.max(initial=1.0)
        smallest = magnitude.min(initial=1.0)
        if not np.isfinite(largest):
            raise ValueError("All operands must be finite")
        if index == 2 and smallest == 0:
            raise ValueError("Every denominator must be nonzero")
        direct = direct and smallest >= 2.0**-340 and largest <= 2.0**340

    # Let the iterator allocate the output. broadcast_shapes stops at 32 axes.
    blocks = np.nditer(
        (*operands, None),
        flags=["external_loop", "buffered", "zerosize_ok"],
        op_flags=[["readonly", "contig"]] * 3 + [["writeonly", "contig", "allocate"]],
        order="C",
        buffersize=16384,
    )
    for a, b, gap, q in blocks:
        if direct:
            np.multiply(a, b, out=q)
            np.divide(q, gap, out=q)
            continue

        _, exponent = np.frexp(a, out=(q, None))
        factor, shift = np.frexp(b)
        np.multiply(q, factor, out=q)
        exponent += shift
        np.frexp(gap, out=(factor, shift))
        np.divide(q, factor, out=q)
        exponent -= shift

        # 1/4 <= |mantissa| <= 2 for nonzero terms. Use the original
        # inputs near either limit to avoid a second rounding there.
        edge = ((exponent <= -1020) | (exponent >= 1023)) & (q != 0)
        np.ldexp(q, exponent, out=q, where=~edge)
        for i in np.flatnonzero(edge):
            x, y, z = map(Fraction.from_float, (a[i], b[i], gap[i]))
            q[i] = float(x * y / z)
    return blocks.operands[-1]
