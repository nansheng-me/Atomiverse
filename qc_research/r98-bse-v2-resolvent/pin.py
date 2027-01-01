#!/usr/bin/env python3
"""Independent shifted linear solves and analytic moments for a singlet TDA model."""

import json

import numpy as np

H = np.array([[0.52, 0.04], [0.04, 0.58]])
D = np.array([[1.0, 0.5, 0.0], [0.5, -0.25, 0.75]])
ETA = 0.02
OMEGA = np.array([-1.0, -0.60, -0.55, -0.50, 0.0, 0.50, 0.55, 0.60, 1.0])


def direct_response(h, d, omega, eta):
    """Solve both shifts for all three Cartesian dipoles at each frequency."""
    identity = np.eye(len(h))
    resonant = np.empty(len(omega), dtype=complex)
    antiresonant = np.empty_like(resonant)
    for i, z in enumerate(omega + 1j * eta):
        shift = z * identity
        resonant[i] = np.trace(d.T @ np.linalg.solve(h - shift, d)) / 3
        antiresonant[i] = np.trace(d.T @ np.linalg.solve(h + shift, d)) / 3
    return resonant, antiresonant, resonant + antiresonant


def moments():
    """Contract the fixed model directly. The area uses exact partial fractions."""
    hd = H @ D
    static = np.linalg.solve(H @ H + ETA**2 * np.eye(len(H)), hd)
    return {
        "strength": 2 * np.trace(D.T @ hd) / 3,
        "static_au": 2 * np.trace(D.T @ static) / 3,
        "area_e2_bohr2": 2 / np.pi * (7 / 24 * np.arctan(0.50 / ETA) + 5 / 12 * np.arctan(0.60 / ETA)),
    }


if __name__ == "__main__":
    r, a, alpha = direct_response(H, D, OMEGA, ETA)
    record = {
        "H_Ha": H.tolist(),
        "D_e_bohr": D.tolist(),
        "eta_Ha": ETA,
        "omega_Ha": OMEGA.tolist(),
        "response_au": {
            name: np.column_stack((values.real, values.imag)).tolist()
            for name, values in (("R", r), ("A", a), ("alpha", alpha))
        },
        "moments": moments(),
    }
    print(json.dumps(record, allow_nan=False))
