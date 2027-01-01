"""CPU variational Monte Carlo for a helium singlet in atomic units."""

from math import isfinite, sqrt
from typing import NamedTuple

import numpy as np


class Estimate(NamedTuple):
    """Energy and sample standard error in hartree, followed by draw counts."""

    mean: float
    standard_error: float
    accepted: int
    proposals: int


def _coefficient(a):
    if np.iscomplexobj(a) or not isfinite(a) or a < 0:
        raise ValueError("a must be real, finite and nonnegative")
    return float(a)


def _scaled_coefficients(a):
    """Constant and slope of J / max(1, a) for energy and density ratios."""
    a = _coefficient(a)
    return (1.0, a) if a <= 1 else (1 / a, 1.0)


def _geometry(pair):
    x = np.asarray(pair, dtype=float)
    if x.shape[-2:] != (2, 3) or not np.isfinite(x).all():
        raise ValueError("expected finite Cartesian positions of shape (..., 2, 3)")
    first, second = x[..., 0, :], x[..., 1, :]
    large = np.abs(x) > np.finfo(float).max / 4
    # A factor of four bounds both the sum of two 3D norms and the separation.
    # Equal large components cancel exactly, so leave short displacements intact.
    far = np.any(large.any(axis=-2) & (first != second), axis=-1)
    scale = np.where(far, 0.25, 1.0)
    delta = first * scale[..., None] - second * scale[..., None]
    x = x * np.where(large.any(axis=-1, keepdims=True), 0.25, 1.0)
    return x, np.hypot.reduce(x, axis=-1), delta, np.hypot.reduce(delta, axis=-1), scale


def amplitude(pair, a=0.5):
    """Unnormalized singlet spatial amplitude for (..., 2, 3) positions in bohr."""
    a = _coefficient(a)
    _, radii, _, u, _ = _geometry(pair)
    # Any radius needing rescaling still gives exactly zero decay in binary64.
    # Apply the decay before multiplying by u so a*u need not fit in a float.
    decay = np.exp(-radii.sum(axis=-1))
    return decay * (decay + (a * decay) * u)


def _direction(vectors, lengths):
    # A subnormal norm can lose almost all its significant bits. Scale both
    # operands of the ratio exactly, then recompute the norm before division.
    tiny = lengths < np.finfo(float).tiny
    if np.any(tiny):
        vectors = vectors * np.where(tiny[..., None], 2.0 ** np.finfo(float).nmant, 1.0)
        lengths = np.hypot.reduce(vectors, axis=-1)
    return vectors / lengths[..., None]


def _energy(directions, delta, u, b, c, scale=1.0):
    # Combine the Coulomb and pair kinetic poles. The physical inverse distance
    # is scale/u and the inverse scaled Jastrow factor is scale/(b*scale+c*u).
    difference = directions[..., 0, :] - directions[..., 1, :]
    cross = np.sum(difference * _direction(delta, u), axis=-1)
    numerator = (b - 2 * c) * scale / u + c + 2 * c * cross
    return -4 + numerator * scale / (b * scale + c * u)


def local_energy(pair, a=0.5):
    """Return HΨ/Ψ in hartree away from electron and nuclear coalescences."""
    b, c = _scaled_coefficients(a)
    x, radii, delta, u, scale = _geometry(pair)
    if np.any(radii == 0) or np.any(u == 0):
        raise ValueError("local energy requires distinct electrons away from the nucleus")
    return _energy(_direction(x, radii), delta, u, b, c, scale)


def vmc(n, a=0.5, *, seed):
    """Estimate the trial energy from n independent accepted pairs using PCG64."""
    b, c = _scaled_coefficients(a)
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("at least two samples are required for a standard error")
    n = int(n)
    rng = np.random.Generator(np.random.PCG64(seed))
    weights = np.array([b**2, 3 * b * c, 42 * c**2 / 16])
    probabilities = weights / weights.sum()
    accepted = proposals = 0
    mean = m2 = 0.0
    while accepted < n:
        size = min(8192, n - accepted)
        shapes = rng.choice((6, 7, 8), size=size, p=probabilities)
        s = rng.gamma(shapes, 0.25)
        f = rng.beta(3, 3, size=size)
        directions = rng.normal(size=(size, 2, 3))
        directions /= np.hypot.reduce(directions, axis=-1, keepdims=True)
        delta = (s * f)[:, None] * directions[:, 0] - (s * (1 - f))[:, None] * directions[:, 1]
        u = np.hypot.reduce(delta, axis=-1)
        keep = rng.random(size) < ((b + c * u) / (b + c * s)) ** 2
        proposals += size
        if not keep.any():
            continue
        energies = _energy(directions[keep], delta[keep], u[keep], b, c)

        # Merge centered moments without subtracting two raw second moments.
        count = energies.size
        batch_mean = energies.mean()
        offset = batch_mean - mean
        centered = energies - batch_mean
        m2 += centered @ centered + offset**2 * accepted * count / (accepted + count)
        accepted += count
        mean += offset * count / accepted
    return Estimate(float(mean), sqrt(m2 / (n * (n - 1))), accepted, proposals)
