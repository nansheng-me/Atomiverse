"""Emit full static W pins from the independent ordered-pair Dyson solve."""

import json
import platform
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
# Both fixture modules import their neighbour bse by its bare name.
with patch.object(sys, "path", [str(FIXTURES / "bse"), *sys.path]):
    from iterative import screen
    from test_bse import interaction

MODEL_ATOL = 1e-13
SI_ATOL = 1e-11


def rank_one():
    """TestBSE.test_scalar, with a single transition and a singular pair metric."""
    y = np.array([[0.2, 0.1], [0.1, 0.3]])
    return np.array([-0.3, 0.2]), 1, np.einsum("pq,rs->pqrs", y, y)


def coupled():
    """TestBSE.test_full_dyson_and_spin, with six coupled transitions."""
    return np.array([-0.6, -0.3, 0.1, 0.11, 0.6]), 2, interaction(5)


def silicon():
    with np.load(FIXTURES / "si.npz", allow_pickle=False) as data:
        return data["eps"], int(data["nocc"]), data["eri"]


if __name__ == "__main__":
    for source, inputs, atol in (
        ("TestBSE.test_scalar", rank_one, MODEL_ATOL),
        ("test_bse.interaction(5), seed 7", coupled, MODEL_ATOL),
        ("fixtures/si.npz", silicon, SI_ATOL),
    ):
        eps, nocc, eri = inputs()
        w = screen(eps, nocc, eri)
        record = {
            "oracle": "fixtures/bse/iterative.py:screen",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "input": source,
            "n": len(eps),
            "nocc": nocc,
            "eps_Ha": eps.tolist(),
            "W_0011_Ha": w[0, 0, 1, 1],
            "W_0a0a_Ha": w[0, nocc, 0, nocc],
            "atol_Ha": atol,
            "rtol": 0,
        }
        print(json.dumps(record, allow_nan=False))
