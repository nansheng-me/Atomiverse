"""Independent ground-state pins from dense paired determinant Hamiltonians."""

import json
import platform
from itertools import product

import numpy as np

ATOL = 1e-12
BASE = (-0.75, 0.25, 0.5, 0.75)
COUPLINGS = (0.1875, -0.1875, 0.0)
OFFSETS = (0.0, 0.5, -0.5, 8.0, -8.0)
CASES = [(*BASE, g, s) for g, s in product(COUPLINGS, OFFSETS)]
# The reference diagonal vanishes, so the small excited diagonal is the full gap.
CASES.extend((-0.75, ha, 1.5, 0.25, 1e-6, 0.0) for ha in (-0.125 + 2**-54, -0.1249995))


def dense_reference(cases):
    """Map rows (h_i, h_a, U_i, U_a, g, s) to (reference, total, correlation, t)."""
    hi, ha, ui, ua, g, shift = np.asarray(cases, dtype=np.float64).T
    blocks = np.empty((len(cases), 2, 2), dtype=np.float64)
    blocks[:, 0, 0] = 2 * hi + ui + shift
    blocks[:, 1, 1] = 2 * ha + ua + shift
    blocks[:, 0, 1] = blocks[:, 1, 0] = g
    values, vectors = np.linalg.eigh(blocks)
    reference = blocks[:, 0, 0]
    total = values[:, 0]
    t = vectors[:, 1, 0] / vectors[:, 0, 0]
    return np.column_stack((reference, total, total - reference, t))


if __name__ == "__main__":
    for case, row in zip(CASES, dense_reference(CASES), strict=True):
        record = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "oracle": "numpy.linalg.eigh",
            "units": {"energy": "Ha", "t": "dimensionless"},
            "input": dict(zip(("h_i", "h_a", "U_i", "U_a", "g", "offset"), case, strict=True)),
            "result": dict(zip(("reference", "total", "correlation", "t"), row, strict=True)),
            "atol_Ha": ATOL,
            "atol_t": ATOL,
            "rtol": 0,
        }
        print(json.dumps(record, allow_nan=False))
