"""Independent 1D oscillator energies, in units of ℏω.

With A = (d/dx + x)/sqrt(2), H = A†A + 1/2. The normalizable null
vector exp(-x²/2) attains the lower bound. Its kinetic and potential
energy densities each contribute x² exp(-x²)/2 to the Rayleigh quotient.
"""

from math import sqrt

from scipy.special import roots_hermite

GROUND = 0.5
A_TRIAL = 0.5
B = 1 - A_TRIAL**2


def stationary_energy(h: float) -> float:
    """Solve the fixed point of selection followed by Euler drift and diffusion."""
    # A Gaussian of variance V gains b*h in precision during selection.
    # Propagation then maps V to h + (1-a*h)² V/(1+b*h*V).
    linear = 2 * A_TRIAL - h
    variance = 2 / (linear + sqrt(linear**2 + 4 * B))
    propagated = h + (1 - A_TRIAL * h) ** 2 * variance / (1 + B * h * variance)
    if not (variance > 0 and abs(propagated - variance) <= 1e-12):
        raise ArithmeticError("stationary variance check failed")
    return (A_TRIAL + B * variance) / 2


if __name__ == "__main__":
    x, w = roots_hermite(8)
    quadrature = w @ (x * x) / w.sum()
    mixed = (A_TRIAL + B / (1 + A_TRIAL)) / 2
    if not (abs(quadrature - GROUND) <= 1e-12 and abs(mixed - GROUND) <= 1e-12):
        raise ArithmeticError("ground-state energy check failed")
    print("E0", GROUND, "quadrature", quadrature, "mixed", mixed)
    for step in (0.4, 0.08):
        print("h", step, "E_h", stationary_energy(step))
    # Without weighting, V = (1-a*h)² V + h for each walker's marginal.
    uniform_variance = 1 / (2 * A_TRIAL - A_TRIAL**2 * 0.08)
    print("uniform h", 0.08, "energy", (A_TRIAL + B * uniform_variance) / 2)
