"""Offline state-space reference for a unit harmonic electric field."""

import json

import numpy as np

CASES = ((1.0, 1.0, 0.25, 1.25), (2.0, 1.5, 0.5, 0.75))
PROBES = np.array([0.0, 0.5, 0.95, 1.0, 1.05, 2.0, -0.5, -0.95, -1.0, -1.05, -2.0])
ATOL = 1e-12
KK_ATOL = 1e-9


def solve(omega, background, natural, damping, strength):
    """Solve for polarization and velocity, then infer loss from frictional power."""
    matrix = np.empty((len(omega), 2, 2), dtype=np.complex128)
    matrix[:, 0, 0] = -1j * omega
    matrix[:, 0, 1] = -1
    matrix[:, 1, 0] = natural**2
    matrix[:, 1, 1] = damping - 1j * omega
    polarization, velocity = np.linalg.solve(matrix, np.array([0.0, strength])).T
    power = np.zeros_like(omega, dtype=np.float64)
    np.divide(damping * abs(velocity) ** 2, strength * omega, out=power, where=omega != 0)
    np.testing.assert_allclose(power, polarization.imag, rtol=0, atol=ATOL, equal_nan=False)
    epsilon = background + polarization
    return epsilon, power, power / abs(epsilon) ** 2


if __name__ == "__main__":
    for case in CASES:
        frequencies = case[1] * PROBES
        eps, absorption, loss = solve(frequencies, *case)
        for w, e, p, longitudinal in zip(frequencies, eps, absorption, loss, strict=True):
            row = {
                "background": case[0],
                "natural": case[1],
                "damping": case[2],
                "strength": case[3],
                "omega": w,
                "real": e.real,
                "imag": e.imag,
                "power": p,
                "loss": longitudinal,
                "atol": ATOL,
                "kk_atol": KK_ATOL,
            }
            print(json.dumps(row, allow_nan=False))
