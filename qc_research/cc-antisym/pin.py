"""Independent determinant model and scalar enumeration of all exchange errors."""

import json
from itertools import product

import numpy as np

OCCUPIED = (0, 1, 2)
VIRTUAL = (0, 1, 2, 3)


def amplitudes(occupied=OCCUPIED, virtual=VIRTUAL):
    """Evaluate a product of two determinants at each ordered set of labels."""
    o, v = len(occupied), len(virtual)
    entries = ((2**i - 2**j) * (3**a - 3**b) / 128 for i, j, a, b in product(occupied, occupied, virtual, virtual))
    return np.fromiter(entries, dtype=np.float64).reshape(o, o, v, v)


def scalar_defects(t2):
    """Enumerate exchange partners separately for every scalar, including both diagonals."""
    occupied = virtual = double = repeated_occupied = repeated_virtual = 0.0
    for (i, j, a, b), x in np.ndenumerate(t2):
        occupied = max(occupied, abs(x + t2[j, i, a, b]))
        virtual = max(virtual, abs(x + t2[i, j, b, a]))
        double = max(double, abs(x - t2[j, i, b, a]))
        if i == j:
            repeated_occupied = max(repeated_occupied, abs(x))
        if a == b:
            repeated_virtual = max(repeated_virtual, abs(x))
    return {
        "occupied": occupied,
        "virtual": virtual,
        "double": double,
        "repeated_occupied": repeated_occupied,
        "repeated_virtual": repeated_virtual,
    }


if __name__ == "__main__":
    t2 = amplitudes()
    pin = {
        "model": "Product of two 2x2 determinants (2^i - 2^j)(3^a - 3^b)/128, dimensionless spin orbitals",
        "occupied": OCCUPIED,
        "virtual": VIRTUAL,
        "shape": t2.shape,
        "t2": t2.tolist(),
        "expected_defects": scalar_defects(t2),
        "atol": 1e-12,
        "rtol": 0,
        "equal_nan": False,
    }
    print(json.dumps(pin, allow_nan=False))
