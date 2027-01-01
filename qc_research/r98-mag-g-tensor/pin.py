"""Independent spin-half Zeeman spectra and polarization identity at unit field energy."""

import json

import numpy as np

ROTATION = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
DIRECTIONS = np.array(
    [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, -1, 0],
        [1, 0, 1],
        [1, 0, -1],
        [0, 1, 1],
        [0, 1, -1],
    ]
)
HELD_OUT = np.array([1, 2, 3])
MODELS = {
    "triaxial": (1, 2, 3),
    "axial": (2, 2, 3),
    "nearly_axial": (2, 2 + 1e-12, 3),
    "isotropic": (2, 2, 2),
    "singular": (0, 2, 3),
}


def dense_gaps(g, directions, b=1.0):
    """Diagonalize b (g n) · σ / 2 with n the unit vector of each nonzero field row."""
    rows = np.asarray(directions, dtype=np.float64)
    unit = rows / np.max(np.abs(rows), axis=1, keepdims=True)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    x, y, z = g @ unit.T
    h = np.empty((len(unit), 2, 2), dtype=np.complex128)
    h[:, 0, 0] = z
    h[:, 1, 1] = -z
    h[:, 0, 1] = x - 1j * y
    h[:, 1, 0] = x + 1j * y
    h *= b / 2
    levels = np.linalg.eigvalsh(h)
    return levels[:, 1] - levels[:, 0]


if __name__ == "__main__":
    record = {}
    for name, principal in MODELS.items():
        g = np.diag(principal) @ ROTATION
        gaps = dense_gaps(g, np.vstack((DIRECTIONS, HELD_OUT)))
        q = gaps[:-1] ** 2
        xx, yy, zz = q[:3]
        xy, xz, yz = (q[3::2] - q[4::2]) / 2
        polarized = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        metric = g.T @ g
        np.testing.assert_allclose(polarized, metric, atol=1e-12, rtol=0)
        record[name] = {
            "gaps": gaps[:-1].tolist(),
            "held_out": gaps[-1].item(),
            "metric": metric.tolist(),
            "polarization_error": np.max(np.abs(polarized - metric)).item(),
        }
    print(json.dumps(record, separators=(",", ":"), allow_nan=False))
