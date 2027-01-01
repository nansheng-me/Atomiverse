"""Offline dense and analytic singlet TDA-BSE references for two interacting clusters."""

import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyscf
import scipy
from pyscf.gw.bse import bse_full_diagonalization

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "bse"
sys.path.insert(0, str(FIXTURES))
try:
    from bse import solve
finally:
    sys.path.pop(0)

EXACT = (8, 0.0)
SPLIT = (24, 1e-7)
DENSE_ATOL = 1e-12
DENSE_PROJECTOR_ATOL = 1e-10
MAX_SPREAD = 4e-7
MIN_GAP = 1e-2
RITZ_ATOL = 1e-10
GRAM_ATOL = 1e-10
PROJECTOR_ATOL = 1e-9


class Reference(NamedTuple):
    """Four dense eigenpairs and the projector onto the isolated lowest three."""

    h: np.ndarray
    energies: np.ndarray
    vectors: np.ndarray
    projector: np.ndarray


def model(n, delta):
    """Return orbital energies in Ha and one symmetric density factor in sqrt(Ha)."""
    gaps = np.r_[0.5 + delta * np.arange(4), np.linspace(0.8, 1.8, n - 4)]
    factor = 0.3 * np.eye(n + 1)
    factor[0, 0] = 0.2
    factor[0, 1:5] = 0.05
    factor[0, 5:] = 0.01
    factor[1:, 0] = factor[0, 1:]
    return np.r_[-0.3, gaps - 0.3], factor


def reference(eps, factor):
    """Cross-check the dense singlet with rank-one screening and auxiliary-space TDA."""
    gaps = eps[1:] - eps[0]
    g = factor[0, 1:]
    shift = 0.06 / (1 + 4 * np.sum(g**2 / gaps))
    h = np.diag(gaps - shift) + 2 * np.outer(g, g)
    dense = solve(eps, np.multiply.outer(factor, factor), 1)
    np.testing.assert_allclose(dense["h_singlet"], h, atol=DENSE_ATOL, rtol=0, equal_nan=False)
    energies = dense["singlet"][:4]
    vectors = dense["singlet_vectors"][:, :4]
    if not (np.isfinite(energies).all() and np.isfinite(vectors).all()):
        raise AssertionError("Nonfinite dense eigenpairs")
    if not (0 <= energies[2] - energies[0] <= MAX_SPREAD and energies[3] - energies[2] >= MIN_GAP):
        raise AssertionError(f"Unresolved three-root cluster (Ha): {energies}")
    projector = vectors[:, :3] @ vectors[:, :3].T

    roots, x, _ = bse_full_diagonalization("s", [1], eps[None, :], factor[None, None, :, :], TDA=True)
    basis = x[0][:3].reshape(3, -1).T
    np.testing.assert_allclose(energies, roots[:4], atol=DENSE_ATOL, rtol=0, equal_nan=False)
    error = np.linalg.norm(projector - basis @ basis.T)
    np.testing.assert_allclose(error, 0, atol=DENSE_PROJECTOR_ATOL, rtol=0, err_msg="PySCF projector error")

    if gaps[3] == gaps[0]:
        exact = np.zeros_like(h)
        exact[:4, :4] = np.eye(4) - 0.25
        np.testing.assert_allclose(energies[:3], 0.5 - shift, atol=DENSE_ATOL, rtol=0, equal_nan=False)
        error = np.linalg.norm(projector - exact)
        np.testing.assert_allclose(error, 0, atol=DENSE_PROJECTOR_ATOL, rtol=0, err_msg="Analytic projector error")
    return Reference(h, energies, vectors, projector)


if __name__ == "__main__":
    for n, delta in (EXACT, SPLIT):
        eps, factor = model(n, delta)
        ref = reference(eps, factor)
        record = {
            "transitions": n,
            "delta_Ha": delta,
            "nocc": 1,
            "eps_Ha": eps.tolist(),
            "factor_sqrt_Ha": factor.tolist(),
            "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "pyscf": pyscf.__version__},
            "tolerances": {
                "rtol": 0,
                "dense_Ha": DENSE_ATOL,
                "dense_projector_fro": DENSE_PROJECTOR_ATOL,
                "max_spread_Ha": MAX_SPREAD,
                "min_gap_Ha": MIN_GAP,
                "ritz_energy_and_residual_Ha": RITZ_ATOL,
                "gram_fro": GRAM_ATOL,
                "projector_fro": PROJECTOR_ATOL,
            },
            "energies_Ha": ref.energies[:3].tolist(),
            "guard_Ha": ref.energies[3],
            "projector": ref.projector.tolist(),
        }
        print(json.dumps(record, allow_nan=False))
