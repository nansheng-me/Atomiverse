"""Independent fixed-filling band energies and analytic dimer pins."""

import numpy as np

SYMMETRIC = (0.0, 0.0, 2.0, 2.0, 1.0)
ASYMMETRIC = (0.15, -0.2, 0.5, 0.35, 0.8)


def analytic(b, t):
    """Exact curvatures for equal sites at N=1 and N=2, in eV/rad²."""
    b, t = float(b), float(t)
    if not b > t > 0:
        raise ValueError("the analytic level ordering requires b > t > 0")
    first = b * t / (4 * (b + t))
    return first, first - b * t / (4 * (b - t))


def dense(eps1, eps2, b1, b2, t, h):
    """Return five-point curvatures and all five gaps for N=1,2 (eV, rad)."""
    eps1, eps2, b1, b2, t, h = map(float, (eps1, eps2, b1, b2, t, h))
    if not np.isfinite(h) or h <= 0:
        raise ValueError("h must be a positive finite angle in radians")
    theta = h * np.arange(-2, 3)
    matrix = np.zeros((5, 4, 4), dtype=np.float64)
    matrix[:, 0, 0], matrix[:, 1, 1] = eps1 - b1, eps1 + b1
    longitudinal = b2 * np.cos(theta)
    matrix[:, 2, 2] = eps2 - longitudinal
    matrix[:, 3, 3] = eps2 + longitudinal
    matrix[:, 2, 3] = matrix[:, 3, 2] = -b2 * np.sin(theta)
    matrix[:, 0, 2] = matrix[:, 2, 0] = -t
    matrix[:, 1, 3] = matrix[:, 3, 1] = -t

    levels = np.linalg.eigvalsh(matrix)
    gaps = np.diff(levels[:, :3], axis=1)
    if not np.all(gaps > 8 * np.finfo(float).eps * np.max(np.abs(levels))):
        raise ValueError("closed or unresolved Fermi gap on the angle stencil")
    energies = np.cumsum(levels[:, :2], axis=1)
    weights = np.array([-1, 16, -30, 16, -1])
    return weights @ (energies - energies[2]) / (12 * h**2), gaps


if __name__ == "__main__":
    print("Symmetric analytic K (N=1,2):", analytic(SYMMETRIC[2], SYMMETRIC[4]))
    for model in (SYMMETRIC, ASYMMETRIC):
        for step in (0.02, 0.01):
            values, gaps = dense(*model, step)
            for n, value in enumerate(values, start=1):
                print(model, n, step, "gap", gaps[:, n - 1].min(), "K", value)
