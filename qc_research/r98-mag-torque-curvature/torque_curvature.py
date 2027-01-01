"""Transverse spin curvature from finite rotations and classical torques."""

import numpy as np
from scipy.spatial.transform import Rotation


def torque_curvature(signs, edges, j, k, h=0.01):
    """Return D(h), D(h/2) and the extrapolated Hessian in meV/rad².

    Signs specify unit spins along ±z. Each row of edges is a distinct
    undirected pair with bilinear j and biquadratic k in meV. The step h
    is in radians. Both matrix indices run over (0x, 0y, 1x, 1y, ...).
    """
    n = len(signs)
    spins = np.zeros((n, 3))
    spins[:, 2] = signs
    # Batch both lab axes and four signed angles for every single-site trial.
    angles = h * np.array([-1.0, 1.0, -0.5, 0.5])
    rotations = Rotation.from_rotvec(np.eye(3)[:2, None, :] * angles[:, None])
    rotated = rotations.apply(spins[:, None, None, :])

    # Each bond contributes to two separate trials, one per moving endpoint.
    # All bonds away from the moving spin have zero torque by collinearity.
    moving, fixed = np.concatenate((edges, edges[:, ::-1])).T
    a = rotated[moving]
    b = spins[fixed, None, None, :]
    dot = np.sum(a * b, axis=-1)
    j = np.tile(np.asarray(j, dtype=np.float64), 2)[:, None, None]
    k = np.tile(np.asarray(k, dtype=np.float64), 2)[:, None, None]
    strength = j + 2 * k * dot
    torque = strength[..., None] * np.cross(a, b)[..., :2]

    derivatives = []
    for offset, step in ((0, h), (2, h / 2)):
        response = (torque[:, :, offset] - torque[:, :, offset + 1]) / (2 * step)
        # Scatter equal and opposite responses into row and column site blocks.
        blocks = np.zeros((n, 2, n, 2))
        response = response.swapaxes(1, 2)
        np.add.at(blocks, (moving, slice(None), moving), response)
        np.add.at(blocks, (fixed, slice(None), moving), -response)
        derivatives.append(blocks.reshape(2 * n, 2 * n))

    coarse, fine = derivatives
    return coarse, fine, (4 * fine - coarse) / 3
