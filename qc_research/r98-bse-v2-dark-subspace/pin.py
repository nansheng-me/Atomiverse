#!/usr/bin/env python3
"""Independent analytic and dense resolvent references for four transitions."""

import json

import numpy as np


def reference():
    """Return spectra indexed by half-width, then frequency, in dipole²/Ha."""
    identity = np.eye(4)
    h = identity / 2 + np.ones((4, 4)) / 8
    dipole = np.array([1.0, 0.0, 0.0, 0.0])
    omega = np.arange(9, 41) / 32
    eta = np.array([1 / 32, 1 / 8])
    z = omega + 1j * eta[:, None]
    shifted = z[..., None, None] * identity - h
    x = np.linalg.solve(shifted, dipole)
    dense = -(x @ dipole.conj()).imag / np.pi

    # The uniform direction has squared overlap 1/4. The rest lies at 1/2 Ha.
    analytic = -(0.75 / (z - 0.5) + 0.25 / (z - 1)).imag / np.pi
    error = np.max(np.abs(dense - analytic))
    np.testing.assert_allclose(dense, analytic, rtol=0, atol=1e-12, equal_nan=False)
    return {
        "hamiltonian_Ha": h.tolist(),
        "dipole_au": dipole.tolist(),
        "poles_Ha": [0.5, 1.0],
        "weights_au2": [0.75, 0.25],
        "oscillator_strengths": [1 / 4, 1 / 6],
        "omega_Ha": omega.tolist(),
        "hwhm_Ha": eta.tolist(),
        "dense_au2_per_Ha": dense.tolist(),
        "analytic_au2_per_Ha": analytic.tolist(),
        "max_error_au2_per_Ha": float(error),
    }


if __name__ == "__main__":
    print(json.dumps(reference(), allow_nan=False))
