"""Independent dense projection of a real-space screened pair potential."""

import json

import numpy as np

ALPHA = 0.5  # Ha^-1
ATOL = 1e-12


def model():
    """Return cell coefficients and bare displacement blocks in Ha."""
    k, s, n = np.ogrid[:3, :4, :4]
    u = np.exp(2j * np.pi * k**2 * s / 11) * np.exp(2j * np.pi * s * n / 4) / 2
    local = np.diag(np.arange(1, 5)) / 4 + 0.03
    forward = 0.05 * np.roll(np.eye(4), 1, axis=0)
    return u, np.stack((local, forward, forward.T))


def reference():
    """Solve Dyson on 12 sites and project onto 12 normalized pair states."""
    u, bare = model()
    cells = np.arange(3)
    v = np.block([[bare[(r - s) % 3] for s in cells] for r in cells])
    dielectric = np.eye(12) + ALPHA * v
    w = np.linalg.solve(dielectric, v)
    phase = np.exp(2j * np.pi * np.outer(cells, cells) / 3) / np.sqrt(3)
    psi = (phase[:, :, None, None] * u[:, None, :, :]).reshape(3, 12, 4)
    orbitals = psi.transpose(1, 0, 2).reshape(12, 12)

    # Enumerate k + Q explicitly. Each column has electron x and hole y.
    electron_k = [1, 2, 0]
    phi = np.column_stack(
        [
            np.kron(psi[ke, :, a], psi[k, :, i].conj())
            for k, ke in enumerate(electron_k)
            for i in range(2)
            for a in (2, 3)
        ]
    )
    phi_dagger = phi.conj().T
    kernel = -(phi_dagger @ (w.reshape(-1, 1) * phi))
    checks = {
        "orbital_overlap": orbitals.conj().T @ orbitals - np.eye(12),
        "pair_overlap": phi_dagger @ phi - np.eye(12),
        "dyson_Ha": dielectric @ w - v,
        "hermiticity_Ha": kernel - kernel.conj().T,
    }
    for residual in checks.values():
        np.testing.assert_allclose(residual, 0, atol=ATOL, rtol=0, equal_nan=False)
    return {
        "units": "Ha",
        "order": "k,i,a (a fastest)",
        "Q": 1,
        "electron_k": electron_k,
        "cells": 3,
        "sites_per_cell": 4,
        "occupied": 2,
        "empty": 2,
        "phase_denominator": 11,
        "bare_Ha": bare.tolist(),
        "alpha_per_Ha": ALPHA,
        "atol_Ha": ATOL,
        "atol_overlap": ATOL,
        "rtol": 0,
        "max_residuals": {key: float(np.max(np.abs(value))) for key, value in checks.items()},
        "real": kernel.real.tolist(),
        "imag": kernel.imag.tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(reference(), allow_nan=False))
