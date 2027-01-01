"""Independent hydrogen expectations in atomic units."""

from math import exp, inf, log

from scipy.integrate import quad
from scipy.special import logsumexp

# At radii log(2) * (1, 2, 3) the exact weight ratio is 4:2:1.
DISCRETE_ENERGY = -9 / 8 + 8 / (21 * log(2))
DISCRETE_ESS = 7 / 3


def energy(b):
    """Variational energy in Hartree from the gradient and Coulomb integrals."""
    return b * b / 2 - b


def radial_energy(b):
    """Integrate the norm, gradient kinetic energy and potential separately."""

    def integral(power, scale):
        return quad(
            lambda r: scale * r**power * exp(-2 * b * r),
            0,
            inf,
            epsabs=1e-13,
            epsrel=1e-13,
        )[0]

    norm = integral(2, 1)
    kinetic = integral(2, b * b / 2)
    potential = integral(1, -1)
    return (kinetic + potential) / norm


def sample_moments(radii, a, b):
    """Direct log-domain energy and ESS for a common draw at moderate exponents."""
    log_ratio = 3 * log(b / a) + 2 * a * radii - 2 * b * radii
    log_norm = logsumexp(log_ratio)
    inverse_mean = exp(logsumexp(log_ratio, b=1 / radii) - log_norm)
    ess = exp(2 * log_norm - logsumexp(2 * log_ratio))
    return (b - 1) * inverse_mean - b * b / 2, ess


if __name__ == "__main__":
    for b in (0.8, 1.0, 1.5):
        integrated = radial_energy(b)
        assert abs(integrated - energy(b)) < 1e-12
        print(b, energy(b), integrated, ((2 * b - 1) / b**2) ** 3)
    print(DISCRETE_ENERGY, DISCRETE_ESS)
