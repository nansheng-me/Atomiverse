"""Independent helium pins from a Cartesian Hamiltonian and a kinetic quadratic form."""

from decimal import Decimal, localcontext

import numpy as np
from scipy.special import roots_laguerre, roots_legendre

PAIRS = (
    ((1, 0, 0), (0, 1, 0)),
    ((0.3, -0.4, 0.2), (-0.6, 0.1, 0.7)),
    ((1, 0, 0), (2, 0, 0)),
)
STEPS = (Decimal("1e-5"), Decimal("5e-6"))


def _distances(coords):
    first, second = coords[:3], coords[3:]
    delta = [x - y for x, y in zip(first, second, strict=True)]
    return tuple(sum(x * x for x in v).sqrt() for v in (first, second, delta))


def stencil(pair, a, h):
    """Apply the six-coordinate Hamiltonian to the trial state, in hartree."""
    with localcontext() as ctx:
        ctx.prec = 50
        coords = [Decimal(float(x)) for electron in pair for x in electron]
        a = Decimal(float(a))

        def psi():
            r1, r2, u = _distances(coords)
            return (-2 * (r1 + r2)).exp() * (1 + a * u)

        center = psi()
        numerator = -30 * len(coords) * center
        for i, x in enumerate(coords):
            for shift, weight in ((-2, -1), (-1, 16), (1, 16), (2, -1)):
                coords[i] = x + h * shift
                numerator += weight * psi()
            coords[i] = x
        r1, r2, u = _distances(coords)
        laplacian = numerator / (12 * h**2)
        return -laplacian / (2 * center) - 2 / r1 - 2 / r2 + 1 / u


def expectation(a, order):
    """Integrate (|grad psi|²/2 + V psi²) / norm in Hylleraas coordinates."""
    a = np.asarray(a, dtype=float)[..., None, None, None]
    x, wx = roots_laguerre(order)
    z, wz = roots_legendre(order)
    s = x[:, None, None] / 4
    y = (1 + z[None, :, None]) / 2
    u = s * y
    t = u * z[None, None, :]
    radial = s**2 - t**2
    weights = wx[:, None, None] * (wz[None, :, None] / 2) * wz[None, None, :]
    measure = weights * radial * u * (s * u / 4)
    potential = 1 / u - 8 * s / radial
    cross = 2 * s * (u**2 - t**2) / (u * radial)
    # A common normalization of the trial state and gradient cancels in the quotient.
    scale = np.maximum(1, a)
    slope = a / scale
    j = 1 / scale + slope * u
    square = j**2
    density = (4 + potential) * square + slope**2 - 2 * slope * j * cross
    axes = (-3, -2, -1)
    return np.sum(measure * density, axis=axes) / np.sum(measure * square, axis=axes)


if __name__ == "__main__":
    for a in (0.5, 0.0):
        for pair in PAIRS:
            for h in STEPS:
                print(f"{pair=} bohr {a=} {h=} bohr local={stencil(pair, a, h)} Ha")
    for order in (4, 8, 12):
        for a, mean in zip((0.5, 0.0), expectation((0.5, 0.0), order), strict=True):
            print(f"{order=} {a=} mean={mean:.16g} Ha")
