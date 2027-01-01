"""Elastic magnetic neutron scattering from static point moments on the CPU."""

import numpy as np


def _real_array(values):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError("Expected real numeric inputs")
    return np.asarray_chkfinite(array, dtype=np.float64, order="C")


def magnetic_scattering(q, positions, moments, form_factors=1.0):
    """Return transverse amplitudes, unpolarized intensities and z-spin intensities.

    q has shape (B, 3) in inverse bohr. Positions in bohr and real moments in
    a common unit have shape (S, 3). Real scalar factors are shared, per site
    (S,), or per reflection and site (B, S). Each q must be nonzero.
    Outputs have shapes (B, 3), (B,) and (B, 2, 2), with outgoing spin first
    and both spin axes ordered +z, -z. Intensities are in squared moment units.
    """
    q = _real_array(q)
    positions = _real_array(positions)
    moments = _real_array(moments)
    factors = _real_array(form_factors)
    if q.ndim != 2 or q.shape[1] != 3 or not len(q):
        raise ValueError("Expected a nonempty (B, 3) array of scattering vectors")
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions) or moments.shape != positions.shape:
        raise ValueError("Expected matching nonempty (S, 3) positions and moments")
    if factors.shape not in ((), (len(positions),), (len(q), len(positions))):
        raise ValueError("Expected a scalar, (S,) or (B, S) form factors")

    # Scale before taking the norm so squaring cannot erase a small nonzero q.
    scale = np.max(np.abs(q), axis=1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("Each scattering vector must be nonzero")
    direction = q / scale
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)

    weights = -1j * (q @ positions.T)
    np.exp(weights, out=weights)
    weights *= factors
    coherent = weights @ moments
    longitudinal = np.einsum("bi,bi->b", direction, coherent)
    transverse = coherent - direction * longitudinal[:, None]

    component_intensities = np.abs(transverse) ** 2
    x, y, _ = transverse.T
    channels = np.empty((len(q), 2, 2))
    channels[:, 0, 0] = channels[:, 1, 1] = component_intensities[:, 2]
    channels[:, 0, 1] = np.abs(x - 1j * y) ** 2
    channels[:, 1, 0] = np.abs(x + 1j * y) ** 2
    return transverse, component_intensities.sum(axis=1), channels
