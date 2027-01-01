"""Inverse fermionic Matsubara transform for the half-filled Hubbard atom."""

from numbers import Real

import numpy as np


def atom_tau(samples, beta, u, tau):
    """Return dimensionless per-spin G(tau) on a vector of times from 0+ to beta-.

    Supply consecutive positive-frequency G(iw) samples in inverse eV starting
    at pi/beta. Times and beta are in inverse eV and the repulsion u is in eV.
    Both beta and u must be real scalars. The transform uses double precision.
    """
    if not isinstance(beta, Real) or not isinstance(u, Real):
        raise ValueError("expected real scalars for beta and u")
    beta, u = float(beta), float(u)
    if not (0 < beta < np.inf and 0 <= u < np.inf):
        raise ValueError("expected finite beta > 0 and u >= 0")

    samples = np.asarray(samples, dtype=np.complex128, order="C")
    if np.iscomplexobj(tau):
        raise ValueError("expected real times")
    tau = np.asarray(tau, dtype=np.float64)
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("expected a nonempty vector of finite Matsubara samples")
    if tau.ndim != 1 or not np.all((tau >= 0) & (tau <= beta)):
        raise ValueError("expected a vector of times in [0, beta]")

    z = 1j * np.pi * (2 * np.arange(samples.size) + 1) / beta
    moment = (u / 2) ** 2
    residual = samples - 1 / z - moment / z**3
    # Successive odd frequencies share a phase ratio for each time.
    first = np.exp(-tau * z[0])
    phase = np.empty((tau.size, samples.size), dtype=np.complex128)
    phase[:, 0] = first
    phase[:, 1:] = (first * first)[:, None]
    np.multiply.accumulate(phase, axis=1, out=phase)
    # Negative frequencies give the complex conjugate of the positive sum.
    return (2 / beta) * (phase @ residual).real - 0.5 + moment * tau * (beta - tau) / 4
