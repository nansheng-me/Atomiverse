"""CPU variational Monte Carlo for a hydrogen 1s Slater exponent."""

import math

import numpy as np


def _check_exponent(a: float) -> None:
    if not math.isfinite(a) or a <= 0:
        raise ValueError("The Slater exponent must be finite and positive")


def sample_radii(a: float, count: int, seed: int) -> np.ndarray:
    """Draw independent radii in bohr for exponent a in inverse bohr."""
    _check_exponent(a)
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.gamma(shape=3, scale=0.5 / a, size=count)


def estimate(a: float, radii: np.ndarray, block_size: int) -> tuple[float, float]:
    """Return dE/da and its block standard error in Hartree times bohr.

    Radii must be real, unmasked, finite and positive, in bohr.
    """
    _check_exponent(a)
    radii = np.asanyarray(radii)
    if (
        np.ma.is_masked(radii)
        or np.iscomplexobj(radii)
        or (radii.dtype == object and any(np.ma.is_masked(x) or np.iscomplexobj(x) for x in radii.flat))
    ):
        raise ValueError("Expected unmasked real radii in bohr")
    radii = np.asarray(radii, dtype=np.float64)
    if radii.ndim != 1 or not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("Expected a vector of finite positive radii in bohr")
    if block_size < 2 or radii.size < 2 * block_size or radii.size % block_size:
        raise ValueError("Need at least two complete blocks of at least two radii each")

    r = radii.reshape(-1, block_size)
    # Constant offsets cancel in the covariance and can round away the variation.
    local_energy = (a - 1) / r
    score = -r
    local_energy -= local_energy.mean(axis=1, keepdims=True)
    score -= score.mean(axis=1, keepdims=True)
    # Unbiased within-block covariance for independent draws.
    gradients = 2 * np.einsum("ij,ij->i", local_energy, score) / (block_size - 1)
    return float(gradients.mean()), float(gradients.std(ddof=1) / math.sqrt(gradients.size))
