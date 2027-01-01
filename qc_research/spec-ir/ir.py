"""Signed dipole derivatives and the fixed-origin translation sum rule on CPU."""

import numpy as np


def _real_array(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    return np.asarray_chkfinite(array, dtype=np.float64)


def derivatives(jacobian, masses, modes, charge):
    """Return weighted rows, signed mode derivatives and the raw translation residual.

    Rows of jacobian (3N, 3) in e and modes (3N, K) use atom-major xyz order.
    Supply positive masses (N,) in u, orthonormal mass-weighted mode columns
    and total charge in e. The first two results have units e/sqrt(u) and
    shapes (3N, 3) and (K, 3). The last is a (3, 3) matrix in e.
    """
    masses = _real_array(masses, "masses")
    jacobian = _real_array(jacobian, "jacobian")
    modes = _real_array(modes, "modes")
    charge = _real_array(charge, "charge")
    if masses.ndim != 1 or not masses.size or np.any(masses <= 0):
        raise ValueError("masses must be a nonempty vector of positive values in u")
    rows = 3 * masses.size
    if jacobian.shape != (rows, 3):
        raise ValueError("jacobian must have shape (3N, 3) in atom-major xyz order")
    if modes.ndim != 2 or modes.shape[0] != rows or not 1 <= modes.shape[1] <= rows:
        raise ValueError("modes must have shape (3N, K) with 1 <= K <= 3N")
    if charge.ndim != 0:
        raise ValueError("charge must be a scalar in e")

    blocks = jacobian.reshape(-1, 3, 3)
    with np.errstate(over="raise", invalid="raise"):
        weighted = (blocks * (1 / np.sqrt(masses))[:, None, None]).reshape(rows, 3)
        residual = blocks.sum(axis=0) - charge * np.eye(3)
        return weighted, modes.T @ weighted, residual
