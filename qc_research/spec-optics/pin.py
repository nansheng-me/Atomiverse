"""Analytic Γ singlet sticks and the imaginary part of their two-pole resolvent."""

import json
import math
from fractions import Fraction


def reference():
    """Return the four-orbital input, exact-stick predictions and sampled density."""
    gap = Fraction(1, 2)
    coupling = Fraction(3, 50) ** 2 + Fraction(2, 25) ** 2
    screening = 1 + 4 * coupling / gap
    shift = Fraction(1, 5) * Fraction(3, 10) / screening

    # The dipole columns project onto u/2 and e3. The direction normal
    # to u in the first two transitions has no dipole and no exchange.
    dark = gap - shift
    first = dark + 2 * coupling
    last = Fraction(4, 5) - shift
    f1, f2 = first / 3, 4 * last / 3
    grid = [float(w) for w in (dark, (dark + first) / 2, first, last)]
    eta = 0.005
    samples = (complex(w, eta) for w in grid)
    density = [-(f1 / (z - first) + f2 / (z - last)).imag / math.pi for z in samples]

    return {
        "nocc": 1,
        "eps_Ha": [-0.4, 0.1, 0.1, 0.4],
        "factor_sqrt_Ha": [
            [0.2, 0.06, 0.08, 0],
            [0.06, 0.3, 0, 0],
            [0.08, 0, 0.3, 0],
            [0, 0, 0, 0.3],
        ],
        "dipoles_bohr": [[0.3, 0, 0], [0.4, 0, 0], [0, 0, 1]],
        "eta_Ha": eta,
        "bright_threshold": 1e-10,
        "energies_Ha": [float(dark), float(first), float(last)],
        "strengths": [0.0, float(f1), float(f2)],
        "bright": [False, True, True],
        "first_bright_Ha": float(first),
        "grid_Ha": grid,
        "absorption_per_Ha": density,
    }


if __name__ == "__main__":
    print(json.dumps(reference(), allow_nan=False))
