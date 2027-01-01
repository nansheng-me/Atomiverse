"""CPU thermal Lanczos quadrature for four open spin-1/2 sites."""

from typing import NamedTuple

import numpy as np
from scipy.linalg import eigh_tridiagonal

DIM = 16
# Each unlike pair changes the diagonal by -1/2 and permits one exchange.
_states = np.arange(DIM)
_rows, _bonds = np.nonzero(((_states ^ (_states >> 1))[:, None] >> np.arange(3)) & 1)
_flipped = _rows ^ (3 << _bonds)
_diagonal = 0.75 - 0.5 * np.bincount(_rows, minlength=DIM)


class ThermalEstimate(NamedTuple):
    """Probe moments (R, B, 3), trace moments (B, 3), U and C (B,)."""

    per_probe: np.ndarray
    moments: np.ndarray
    energy: np.ndarray
    heat_capacity: np.ndarray


def sign_probes():
    """Draw the reproducible ensemble of 512 real unit probes."""
    rng = np.random.Generator(np.random.PCG64(98))
    return rng.choice([-1.0, 1.0], size=(512, DIM)) / np.sqrt(DIM)


def _apply(q):
    """Apply Sz Sz and both spin exchanges in the computational basis."""
    exchanges = np.bincount(_rows, weights=q[_flipped], minlength=DIM)
    return _diagonal * q + 0.5 * exchanges


def _quadrature(probe, steps):
    """Compute Ritz nodes and first-component weights for a unit probe."""
    basis = np.empty((steps, DIM))
    diagonal = np.empty(steps)
    off = np.empty(steps - 1)
    basis[0] = probe
    for j, q in enumerate(basis):
        residual = _apply(q)
        if j:
            residual -= off[j - 1] * basis[j - 1]
        diagonal[j] = q @ residual
        if j + 1 == steps:
            break
        residual -= diagonal[j] * q
        # Remove roundoff along the entire Krylov basis before testing closure.
        active = basis[: j + 1]
        residual -= (active @ residual) @ active
        off[j] = np.linalg.norm(residual)
        if off[j] <= 64 * np.finfo(float).eps * 2.25:
            break
        basis[j + 1] = residual / off[j]

    nodes, vectors = eigh_tridiagonal(diagonal[: j + 1], off[:j])
    return nodes, vectors[0] ** 2


def estimate(probes, beta, steps=DIM):
    """Estimate the full thermal trace from real unit rows at inverse temperatures."""
    if np.iscomplexobj(probes) or np.iscomplexobj(beta):
        raise ValueError("probes and beta must be real")
    probes = np.ascontiguousarray(probes, dtype=float)
    beta = np.asarray(beta, dtype=float)
    if probes.ndim != 2 or probes.shape[1] != DIM or len(probes) == 0:
        raise ValueError("supply one or more probes as rows of length 16")
    if not np.allclose(np.linalg.norm(probes, axis=1), 1, atol=1e-14, rtol=0):
        raise ValueError("each probe must have unit norm")
    if beta.ndim != 1 or not beta.size or not np.all(np.isfinite(beta) & (beta >= 0)):
        raise ValueError("supply a vector of finite nonnegative inverse temperatures")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or not 1 <= steps <= DIM:
        raise ValueError("steps must be an integer from 1 through 16")

    per_probe = np.empty((len(probes), len(beta), 3))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for row, probe in zip(per_probe, probes, strict=True):
            nodes, weights = _quadrature(probe, steps)
            first = weights * nodes
            row[:] = np.exp(-np.outer(beta, nodes)) @ np.column_stack((weights, first, first * nodes))
        moments = DIM * per_probe.mean(axis=0)
        z, m1, m2 = moments.T
        energy = m1 / z
        heat_capacity = beta**2 * (m2 / z - energy**2)
    return ThermalEstimate(per_probe, moments, energy, heat_capacity)
