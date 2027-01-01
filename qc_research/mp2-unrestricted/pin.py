"""Check a small external UMP2 record by solving for determinant coefficients."""

import json
import math
import sys
from itertools import product

import numpy as np


def dense_energy(record):
    """Solve D x = -g in (i,J,a,B) determinant order and return gᵀx in Ha."""
    alpha, beta = record["eps_Ha"]
    na, nb = record["nocc"]
    block = record["ovOV_Ha"]
    va, vb = len(alpha) - na, len(beta) - nb
    if record["axes"] != "i,a,J,B" or np.shape(block) != (na, va, nb, vb) or min(na, va, nb, vb) < 1:
        raise ValueError("inconsistent mixed-spin excitation space")

    costs = []
    couplings = []
    for i, j, a, b in product(range(na), range(nb), range(va), range(vb)):
        costs.append(math.fsum((alpha[na + a], -alpha[i], beta[nb + b], -beta[j])))
        couplings.append(block[i][a][j][b])
    if not np.isfinite(costs).all() or min(costs) <= 0:
        raise ValueError("invalid determinant excitation cost")
    g = np.asarray_chkfinite(couplings, dtype=np.float64)
    x = np.linalg.solve(np.diag(costs), -g)
    return float(g @ x)


if __name__ == "__main__":
    data = json.load(sys.stdin)
    reference = data["e_corr_os_Ha"]
    if not np.isfinite(reference) or reference >= 0:
        raise ValueError("expected a finite negative water cation reference")
    np.testing.assert_allclose(dense_energy(data), reference, atol=1e-12, rtol=0, equal_nan=False)
    print(json.dumps(data, allow_nan=False, indent=2))
