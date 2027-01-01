"""Offline dense Γ-point TDA action pins. Run with qc_research on PYTHONPATH."""

import json
from pathlib import Path

import numpy as np
from fixtures.bse.bse import solve

# TestBSE.test_scalar gives W[00,11] = 0.06 / (1 + 4 * 0.01 / 0.5).
SCALAR_HA = {spin: 0.5 - 0.06 / 1.08 + exchange for spin, exchange in (("triplet", 0.0), ("singlet", 0.02))}
SILICON = Path(__file__).resolve().parents[1] / "fixtures" / "si.npz"


def cases():
    """Yield the analytic pair and silicon inputs with dimensionless trial columns."""
    pair = np.array([[0.2, 0.1], [0.1, 0.3]])
    yield "TestBSE.test_scalar", np.array([-0.3, 0.2]), np.multiply.outer(pair, pair), 1, np.ones((1, 1)), 1e-13

    with np.load(SILICON, allow_pickle=False) as data:
        eps, eri, m = data["eps"], data["eri"], int(data["nocc"])
    size = m * (eps.size - m)
    x = np.random.default_rng(505).standard_normal((size, 4))
    x[:, -1] = 0
    x[-1, -1] = 1
    yield SILICON.name, eps, eri, m, x, 1e-12


if __name__ == "__main__":
    for name, eps, eri, m, x, atol in cases():
        dense = solve(eps, eri, m)
        for spin in ("triplet", "singlet"):
            y = dense["h_" + spin] @ x
            if name == "TestBSE.test_scalar":
                np.testing.assert_allclose(y, [[SCALAR_HA[spin]]], atol=atol, rtol=0, equal_nan=False)
            record = {
                "input": name,
                "spin": spin,
                "bands": eps.size,
                "nocc": m,
                "ordering": "p = i*(bands-nocc) + a-nocc",
                "x_dimensionless": x.tolist(),
                "y_Ha": y.tolist(),
                "atol_Ha": atol,
                "rtol": 0,
            }
            print(json.dumps(record, allow_nan=False))
