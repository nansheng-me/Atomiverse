"""CPU exchange tensors in meV for directed bonds with axial spins."""

import numpy as np

_FRAME_TOL = 1e-12


def _matrix(value, name):
    matrix = np.asarray(value)
    if matrix.shape[-2:] != (3, 3) or matrix.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real with shape (..., 3, 3)")
    return np.asarray_chkfinite(matrix, dtype=np.result_type(matrix.dtype, np.float64))


def _axial(frame, name):
    q = _matrix(frame, name)
    # Bound entries first so even a grossly scaled frame cannot overflow the Gram matrix.
    if np.any(np.abs(q) > 1 + _FRAME_TOL):
        raise ValueError(f"{name} must have orthonormal columns")
    if np.any(np.abs(q.swapaxes(-1, -2) @ q - np.eye(3)) > _FRAME_TOL):
        raise ValueError(f"{name} must have orthonormal columns")
    # NumPy's determinant requires float64 here. Keep the original axes for rotation.
    det = np.linalg.det(q.astype(np.float64, copy=False))
    if np.any(np.abs(np.abs(det) - 1) > _FRAME_TOL):
        raise ValueError(f"{name} must have determinant of magnitude one")
    return np.sign(det)[..., None, None] * q


def _rotate(left, tensor, right):
    # Both products preserve the Frobenius norm, at most 3 times the largest
    # entry. Two bits of headroom therefore cover both sets of dot products.
    if np.any(np.abs(tensor) > np.finfo(np.float64).max / 4):
        # Use extra precision where available to avoid rounding up at the limit.
        scaled = np.ldexp(tensor, -2, dtype=np.longdouble)
        try:
            with np.errstate(over="raise"):
                return np.ldexp(left @ scaled @ right, 2).astype(np.float64)
        except FloatingPointError as exc:
            raise ValueError("rotated exchange must fit in float64") from exc
    return (left @ tensor @ right).astype(np.float64, copy=False)


def to_global(local, q_i, q_j):
    """Express local exchange in global axes given the two spatial frames (columns)."""
    left, right = _axial(q_i, "q_i"), _axial(q_j, "q_j")
    return _rotate(left, _matrix(local, "local"), right.swapaxes(-1, -2))


def to_local(global_tensor, q_i, q_j):
    """Express global exchange in the two sites' local axial spin coordinates."""
    left, right = _axial(q_i, "q_i"), _axial(q_j, "q_j")
    return _rotate(left.swapaxes(-1, -2), _matrix(global_tensor, "global_tensor"), right)
