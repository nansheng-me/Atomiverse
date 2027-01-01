"""Generate independent signed spectra with the full nonsymmetric BSE matrix."""

import json

import numpy as np
import scipy
from numpy.testing import assert_allclose
from scipy.linalg import eigvals, eigvalsh


def dense_roots(A, B, atol):
    """Check the doubled spectrum before returning its sorted real parts in Ha."""
    values = eigvals(np.block([[A, B], [-B, -A]]))
    n = len(A)
    if values.shape != (2 * n,) or not np.isfinite(values).all():
        raise ValueError("expected 2N finite eigenvalues")
    assert_allclose(values.imag, 0, atol=atol, rtol=0, equal_nan=False)
    if np.count_nonzero(values.real < 0) != n or np.count_nonzero(values.real > 0) != n:
        raise ValueError("expected N roots of each sign")
    signed = np.sort(values.real)
    assert_allclose(signed[:n], -signed[n:][::-1], atol=atol, rtol=0, equal_nan=False)
    return signed


if __name__ == "__main__":
    # TestBSE.test_scalar in fixtures/bse/test_bse.py gives a rank-one dielectric.
    cases = [
        ("scalar", np.array([[0.5 - 0.06 / 1.08 + 0.02]]), np.array([[0.02 - 0.01 / 1.08]])),
        ("noncommuting", np.array([[0.6, 0.08], [0.08, 0.9]]), np.array([[0.07, 0.04], [0.04, -0.03]])),
        ("repeated", np.diag([0.8, 0.8, 1.2]), np.diag([0.1, -0.1, 0.2])),
    ]
    for name, A, B in cases:
        atol = 1e-13 if name == "scalar" else 1e-11
        full = dense_roots(A, B, atol)
        tda = dense_roots(A, np.zeros_like(B), atol)
        assert_allclose(tda[len(A) :], eigvalsh(A), atol=atol, rtol=0, equal_nan=False)
        if name == "scalar":
            energy = np.sqrt(A[0, 0] ** 2 - B[0, 0] ** 2)
            assert_allclose(full, [-energy, energy], atol=atol, rtol=0, equal_nan=False)
        record = {
            "case": name,
            "units": "Ha",
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "atol": atol,
            "rtol": 0,
            "A": A.tolist(),
            "B": B.tolist(),
            "full": full.tolist(),
            "tda": tda.tolist(),
        }
        print(json.dumps(record, allow_nan=False))
