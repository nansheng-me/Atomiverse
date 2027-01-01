"""Connected longitudinal spin response of the half-filled Hubbard atom."""

import math

import numpy as np


def spin_response(u, beta, n_tau):
    """Return χzz, its frequency sum divided by β, and the squared local moment.

    Supply a repulsive interaction u in eV, a vector of inverse temperatures
    in inverse eV and a positive grid size. Each row of χzz follows FFT order
    in inverse eV. Both dimensionless outputs have one entry per temperature.
    """
    beta = np.asarray(beta, dtype=np.float64)
    if not math.isfinite(u) or u < 0:
        raise ValueError("u must be finite and nonnegative")
    if beta.ndim != 1 or not beta.size or not np.all(np.isfinite(beta) & (beta > 0)):
        raise ValueError("beta must be a nonempty vector of finite positive values")
    if n_tau < 1:
        raise ValueError("n_tau must be positive")

    # The two singly occupied states lie u/2 below the other two states.
    moment2 = 1.0 / (1.0 + np.exp((-0.5 * u) * beta))
    samples = np.empty((beta.size, n_tau), dtype=np.float64)
    samples[:] = moment2[:, None] / 4.0
    chi_zz = np.fft.ifft(samples, axis=-1)
    # Sum χzz/β before scaling because 1/β can overflow for subnormal β.
    total = chi_zz.sum(axis=-1)
    chi_zz *= beta[:, None]
    return chi_zz, total, moment2
