"""Even-singlet CCSD for the unshifted half-filled Hubbard dimer."""

from math import hypot, isfinite
from typing import NamedTuple


class State(NamedTuple):
    """Signed cluster amplitudes and projections in hopping units."""

    s_alpha: float
    s_beta: float
    d: float
    energy_over_t: float
    residual_over_t: float


def project(x: float, d: float) -> State:
    """Project the even CC equations for a trial double d at x = U/t."""
    energy = -2.0 + 0.5 * x * (1.0 + d)
    residual = 0.5 * x * (1.0 - d * d) + 4.0 * d
    return State(0.0, 0.0, d, energy, residual)


def solve(t: float, interaction: float) -> State:
    """Return the ground state for positive hopping t and on-site U in the same units."""
    if not isfinite(t) or t <= 0.0:
        raise ValueError("hopping t must be finite and positive")
    x = interaction / t
    if not isfinite(x):
        raise ValueError("U/t must be finite")
    # Rationalize the root continuous at U = 0 to avoid subtracting nearly equal terms.
    gap = hypot(4.0, x)
    state = project(x, -x / (4.0 + gap))
    if x > 0.0:
        # As d approaches -1, rounding in 1 + d can reverse the sign of the energy.
        return state._replace(energy_over_t=-4.0 / (0.5 * x + 0.5 * gap))
    return state
