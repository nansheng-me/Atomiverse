"""Independent full-rank synthetic Coulomb integrals in Hartree."""

import json
import platform
from itertools import product

import numpy as np
import pyscf
from pyscf import ao2mo

NORB = 5
NOCC = 2
PAIRS = [(p, q) for p in range(NORB) for q in range(p + 1)]
OV = list(product(range(NOCC), range(NOCC, NORB)))
OV_ROWS = [a * (a + 1) // 2 + i for i, a in OV]
SUPERDIAGONAL = 0.25
ATOL_HA = 1e-12
CONTROL_MIN_HA = 1e-6


def reference():
    """Construct exact dyadic pair values and independently unpack (ia|jb)."""
    k = np.arange(len(PAIRS))
    u = (-1) ** k * (k + 1) / 32
    packed = np.diag(1 + k / 16) + np.outer(u, u)
    eri = ao2mo.restore(1, packed, NORB)
    ov = eri[:NOCC, NOCC:, :NOCC, NOCC:].reshape(len(OV), len(OV))
    np.testing.assert_array_equal(ov, packed[np.ix_(OV_ROWS, OV_ROWS)])
    if np.linalg.matrix_rank(packed) != 15 or np.linalg.matrix_rank(ov) != 6:
        raise ValueError("expected full pair and occupied-virtual ranks of 15 and 6")
    return packed, ov


if __name__ == "__main__":
    packed, ov = reference()
    record = {
        "units": "Ha",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pyscf": pyscf.__version__},
        "norb": NORB,
        "nocc": NOCC,
        "pairs": PAIRS,
        "ov_pairs": OV,
        "ov_rows": OV_ROWS,
        "formula": "G[k,l] = delta[k,l]*(1+k/16) + (-1)**(k+l)*(k+1)*(l+1)/1024",
        "basis_superdiagonal": SUPERDIAGONAL,
        "atol": ATOL_HA,
        "rtol": 0,
        "control_min_error": CONTROL_MIN_HA,
        "packed": packed.tolist(),
        "ov": ov.tolist(),
    }
    print(json.dumps(record, allow_nan=False))
