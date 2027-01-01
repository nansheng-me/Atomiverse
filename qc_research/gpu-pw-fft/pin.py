"""Independent signed-mode Fourier sums for the complex PW regression."""

import cmath
import json
from itertools import product
from math import cos, prod, tau

import numpy as np

DIMS = (4, 6, 8)
MODES = [(-1, 2, -3), (2, -1, 1), (0, 0, 0), (1, 0, 0), (0, -2, 2), (-1, 1, -4)]
SLOTS = [131, 46, 0, 1, 64, 103]
COEFFICIENTS = np.array(
    [
        [0.2 + 0.3j, -0.7j, 0.4 - 0.1j, 0.5 + 0.6j, -0.3 + 0.2j, 0.1],
        [-0.5j, 0.4 + 0.2j, -0.6 + 0.3j, 0.2j, 0.5 - 0.4j, -0.2 - 0.1j],
    ]
)


def reference():
    """Evaluate E c and E† f/N directly, with no wrapped indices or FFTs."""
    nx, ny, nz = DIMS
    points = list(product(range(nz), range(ny), range(nx)))
    phases = [
        [cmath.exp(1j * tau * (h * x / nx + k * y / ny + ell * z / nz)) for h, k, ell in MODES] for z, y, x in points
    ]
    waves = np.array(
        [[sum(p * c for p, c in zip(row, band, strict=True)) for row in phases] for band in COEFFICIENTS.tolist()]
    )
    potential = np.array([1 + 0.5 * cos(tau * x / nx) for _, _, x in points])
    impulse = np.zeros((1, prod(DIMS)), dtype=np.complex128)
    impulse[0, 81] = 0.75 - 0.5j  # (x, y, z) = (1, 2, 3)

    def project(fields):
        return np.array(
            [
                [
                    sum(p.conjugate() * v for p, v in zip(column, f, strict=True)) / len(f)
                    for column in zip(*phases, strict=True)
                ]
                for f in fields.tolist()
            ]
        )

    return {
        "coefficients": COEFFICIENTS,
        "waves": waves,
        "potential": potential,
        "impulse": impulse,
        "projection": project(impulse),
        "weighted": project(potential * waves),
    }


if __name__ == "__main__":
    record = {"dimensions_xyz": DIMS, "modes_hkl": MODES, "slots": SLOTS, "order": "band,z,y,x (x fastest)"}
    for name, values in reference().items():
        encoded = np.stack((values.real, values.imag), axis=-1) if np.iscomplexobj(values) else values
        record[name] = encoded.tolist()
    print(json.dumps(record, allow_nan=False))
