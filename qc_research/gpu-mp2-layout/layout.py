"""CPU simulation of an MP2 integral tile with the first index contiguous."""

import numpy as np


def ovov(eri, occ_left, vir_left, occ_right, vir_right):
    """Transform real chemist ERIs to a Fortran-contiguous FP64 (i, a, j, b) block.

    Supply a full (n, n, n, n) AO tensor and four finite AO-by-MO matrices.
    The result has the units of eri for dimensionless coefficients.
    """
    eri = np.asarray(eri)
    blocks = tuple(map(np.asarray, (occ_left, vir_left, occ_right, vir_right)))
    if eri.ndim != 4 or not eri.size or eri.shape != (eri.shape[0],) * 4:
        raise ValueError("expected a nonempty AO tensor of shape (n, n, n, n)")
    n = eri.shape[0]
    if any(c.ndim != 2 or c.shape[0] != n or not c.shape[1] for c in blocks):
        raise ValueError("each coefficient block needs n AO rows and at least one MO column")
    if any(a.dtype.kind not in "iuf" for a in (eri, *blocks)):
        raise ValueError("integrals and coefficients must be real numbers")

    # Contract a row-major input directly. The next reshape then packs
    # only the partially transformed tensor, avoiding an n**4 layout copy.
    order = "C" if eri.flags.c_contiguous else "F"
    current = np.asarray_chkfinite(eri, dtype=np.float64, order=order)
    for block in blocks:
        coeff = np.asarray_chkfinite(block, dtype=np.float64, order="F")
        # The contracted axis moves to the end, exposing the next AO index.
        rows = current.reshape(n, -1, order=order).T
        product = np.matmul(rows, coeff, order=order)
        current = product.reshape(*current.shape[1:], coeff.shape[1], order=order)
        order = "F"
    return current
