"""Bare three-dimensional Coulomb diagonal in a Bloch plane-wave basis."""

import math
from fractions import Fraction
from itertools import count

import numpy as np


def _four_pi_bounds():
    """Bracket 4π by successive partial sums of Machin's alternating series."""
    total = 0
    for n in count(1, 2):
        term = (Fraction(64, 5**n) - Fraction(16, 239**n)) / n
        if n % 4 == 1:
            total += term
        else:
            upper = total
            total -= term
            yield total, upper


def split_coulomb(q, G):
    """Split Cartesian q (3,) and G (N, 3) in inverse bohr on CPU.

    Return the unique G=0 index, head (None at exact Γ), and remaining
    diagonal in input order. Both numerical outputs use Ha bohr³.
    Raise ValueError for invalid inputs, an extra pole or a multiplier
    that overflows float64 or rounds to zero.
    """
    q = np.asarray(q)
    G = np.asarray(G)
    if q.shape != (3,) or G.ndim != 2 or G.shape[1] != 3:
        raise ValueError("expected q (3,) and G (N, 3)")
    if q.dtype.kind not in "iuf" or G.dtype.kind not in "iuf":
        raise ValueError("q and G must be real numeric arrays")
    # A nonzero extended-precision component must never become an exact zero.
    try:
        with np.errstate(over="raise", under="raise"):
            q = np.asarray_chkfinite(q, dtype=np.float64)
            G = np.asarray_chkfinite(G, dtype=np.float64, order="C")
    except FloatingPointError as error:
        raise ValueError("q or G outside float64 range") from error

    zeros = np.flatnonzero((G[:, 0] == 0) & (G[:, 1] == 0) & (G[:, 2] == 0))
    if zeros.size != 1:
        raise ValueError("G must contain exactly one zero vector")
    index = int(zeros[0])
    gamma = not q.any()
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        shifted = G + q
        diagonal = np.einsum("ij,ij->i", shifted, shifted)
        np.divide(4 * math.pi, diagonal, out=diagonal)

        # A squared norm can overflow or round low enough to overflow the quotient.
        retry = (diagonal == 0) | (diagonal >= np.finfo(float).max / 2)
        if gamma:
            retry[index] = False

    if retry.any():
        # Form the norm before any rounding of q + G. Reuse the tightest
        # bounds reached so far for the remaining exceptional rows.
        shift = tuple(map(Fraction, q))
        bounds = _four_pi_bounds()
        lower, upper = next(bounds)
        for row in np.flatnonzero(retry):
            norm2 = sum((x + Fraction(y)) ** 2 for x, y in zip(shift, G[row], strict=True))
            if not norm2:
                raise ValueError("singular q + G")
            zero = norm2 / 2**1075
            overflow = norm2 * (2**1024 - 2**970)
            while True:
                if upper <= zero or lower >= overflow:
                    raise ValueError("Coulomb term outside float64 range")
                if zero < lower and upper < overflow:
                    value = float(lower / norm2)
                    if value == float(upper / norm2):
                        diagonal[row] = value
                        break
                lower, upper = next(bounds)

    head = None if gamma else float(diagonal[index])
    return index, head, np.delete(diagonal, index)
