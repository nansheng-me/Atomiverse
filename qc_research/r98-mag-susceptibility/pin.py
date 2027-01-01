"""Independent static susceptibility from finite fields in the original basis."""

import json

import numpy as np
from model import BETAS, CASES, MOMENTS, hamiltonian
from scipy.linalg import expm


def field_derivative(h0, moments, beta):
    """Return the fine Richardson tensor and its max change from the coarse one."""
    derivatives = []
    for h in (1e-3, 5e-4, 2.5e-4):
        fields = np.concatenate([h * moments, -h * moments])
        weights = expm(-beta * (h0 - fields))
        traces = np.einsum("kab,iba->ki", weights, moments)
        means = traces / weights.trace(axis1=1, axis2=2)[:, None]
        if not np.isfinite(means).all() or np.max(np.abs(means.imag)) > 2e-12:
            raise ArithmeticError("Expected finite real thermal moments")
        derivatives.append((means[:3] - means[3:]).real.T / (2 * h))

    full, half, quarter = derivatives
    coarse = (4 * half - full) / 3
    fine = (4 * quarter - half) / 3
    return fine, np.max(np.abs(fine - coarse))


if __name__ == "__main__":
    for d, b in CASES:
        for beta in BETAS:
            chi, change = field_derivative(hamiltonian(d, b), MOMENTS, beta)
            record = {"D": d, "b": b, "beta": beta, "chi": chi.tolist(), "step_change": change}
            print(json.dumps(record, allow_nan=False))
