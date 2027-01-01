"""One-body transitions in three spatial orbitals with two α and one β electrons."""

import numpy as np


def _links():
    """Enumerate (p, q, bra, ket, sign) for a†_q a_p once for this sector."""
    masks = [a | (b << 3) for a in (0b011, 0b101, 0b110) for b in (0b001, 0b010, 0b100)]
    address = {mask: i for i, mask in enumerate(masks)}
    for j, ket in enumerate(masks):
        for p in range(6):
            if not ket & (1 << p):
                continue
            reduced = ket ^ (1 << p)
            below_p = (ket & ((1 << p) - 1)).bit_count()
            start = 3 * (p // 3)
            for q in range(start, start + 3):
                if reduced & (1 << q):
                    continue
                i = address[reduced | (1 << q)]
                below_q = (reduced & ((1 << q) - 1)).bit_count()
                yield p, q, i, j, (-1) ** (below_p + below_q)


_P, _Q, _BRA, _KET, _SIGN = np.array(list(_links())).T


def transition_density(left, right):
    """Return dimensionless T[p,q] = <left|a†_q a_p|right> as a complex128 (6,6) array.

    Both CI arrays have shape (3,3), with increasing α masks on rows and
    increasing β masks on columns. Modes are α0, α1, α2, β0, β1, β2.
    """
    bra = np.asarray(left, dtype=np.complex128)
    ket = np.asarray(right, dtype=np.complex128)
    if bra.shape != (3, 3) or ket.shape != (3, 3):
        raise ValueError("expected two (3, 3) CI arrays")
    if not (np.isfinite(bra).all() and np.isfinite(ket).all()):
        raise ValueError("CI coefficients must be finite")

    result = np.zeros((6, 6), dtype=np.complex128)
    with np.errstate(over="raise", invalid="raise"):
        terms = bra.ravel()[_BRA].conj() * ket.ravel()[_KET] * _SIGN
        np.add.at(result, (_P, _Q), terms)
    return result
