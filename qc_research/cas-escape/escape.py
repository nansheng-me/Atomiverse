"""Paired, one-direction orbital restarts for a real CAS(2,1) with rank-one ERIs."""

from dataclasses import dataclass
from math import cos, isfinite, pi, sin

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class Branch:
    """One signed trial and its relaxed point, in radians and Hartree."""

    start: float
    start_orbital: np.ndarray
    start_energy: float
    angle: float
    energy: float


@dataclass(frozen=True)
class Result:
    """Seed diagnostics, attempted branches (+ then −), and the retained state."""

    seed_energy: float
    slope: float
    curvature: float
    branches: tuple[Branch, ...]
    angle: float
    orbital: np.ndarray
    energy: float

    @property
    def drop(self) -> float:
        """Return the accepted energy decrease in Hartree."""
        return self.seed_energy - self.energy


def escape(h, factor, seed, tangent, *, min_drop=1e-10) -> Result:
    """Relax both signs of a stationary unstable rotation and retain a strict improvement.

    Supply real symmetric h and ERI factor B, and orthonormal seed and tangent
    vectors. Energies and min_drop are in Hartree. An unbracketed or failed
    branch raises RuntimeError, so a partial search cannot select a winner.
    """
    inputs = (h, factor, seed, tangent)
    if any(np.iscomplexobj(x) for x in inputs):
        raise ValueError("real orbitals and matrices required")
    h, factor, seed, tangent = (np.ascontiguousarray(x, dtype=np.float64) for x in inputs)
    if seed.ndim != 1 or tangent.shape != seed.shape or h.shape != (seed.size, seed.size) or factor.shape != h.shape:
        raise ValueError("expected two vectors and two matching square matrices")
    if not isfinite(min_drop) or min_drop < 0:
        raise ValueError("min_drop must be finite and nonnegative")
    plane = np.stack((seed, tangent))
    if not np.isfinite(plane).all() or not np.allclose(plane @ plane.T, np.eye(2), atol=1e-12, rtol=0):
        raise ValueError("seed and tangent must be orthonormal")
    for matrix in (h, factor):
        if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, atol=1e-12, rtol=0):
            raise ValueError("finite symmetric matrices required")

    # Subtract the seed in each projected form before evaluating small rotations.
    (h00, h01), (h10, h11) = plane @ h @ plane.T
    (b00, b01), (b10, b11) = plane @ factor @ plane.T
    initial = 2 * h00 + b00**2
    # Combine the terms linear in the form changes before multiplying by sin and cos.
    b_cross, b_diff = b01 + b10, b11 - b00
    cross = h01 + h10 + b00 * b_cross
    diff = (h11 - h00) + b00 * b_diff

    def energy_change(theta):
        c, s = cos(theta), sin(theta)
        db = s * (b_cross * c + b_diff * s)
        return 2 * s * (cross * c + diff * s) + db**2

    probe, step = 1e-4, pi / 10
    plus, minus = energy_change(probe), energy_change(-probe)
    slope = (plus - minus) / (2 * probe)
    curvature = (plus + minus) / probe**2
    if not isfinite(initial) or not isfinite(slope) or not isfinite(curvature):
        raise ValueError("nonfinite energy derivatives")
    if abs(slope) > 1e-7 or curvature >= -1e-6:
        return Result(initial, slope, curvature, (), 0.0, seed.copy(), initial)

    trials = []
    for start in (step, -step):
        value = energy_change(start)
        if not isfinite(value) or value >= 0:
            raise RuntimeError(f"no downhill start at {start} rad")
        best = value
        for index in range(2, 6):  # Last sample is at ±π/2.
            sample = energy_change(index * start)
            if not isfinite(sample):
                raise RuntimeError("nonfinite bracket energy")
            if sample > best:
                break
            best = sample
        else:
            raise RuntimeError(f"no uphill bracket for start {start} rad")

        bounds = sorted(((index - 2) * start, index * start))
        fit = minimize_scalar(energy_change, bounds=bounds, method="bounded", options={"xatol": 1e-12, "maxiter": 100})
        if not fit.success or not isfinite(fit.x) or not isfinite(fit.fun):
            raise RuntimeError(f"relaxation failed for start {start} rad")
        u = cos(start) * seed + sin(start) * tangent
        trials.append(Branch(start, u, initial + value, fit.x, initial + fit.fun))

    winner = min(trials, key=lambda trial: energy_change(trial.angle))
    orbital = cos(winner.angle) * seed + sin(winner.angle) * tangent
    final = 2 * (orbital @ h @ orbital) + (orbital @ factor @ orbital) ** 2
    if not isfinite(final):
        raise RuntimeError("nonfinite selected energy")
    if initial - final <= min_drop:
        return Result(initial, slope, curvature, tuple(trials), 0.0, seed.copy(), initial)
    return Result(initial, slope, curvature, tuple(trials), winner.angle, orbital, final)
