"""Independent static and spectral pins for the dimensionless forced oscillator."""

import json
import math
import warnings

from scipy.integrate import IntegrationWarning, quad

STRENGTH, OMEGA, GAMMA = 3.0, 2.0, 1.0
STATIC = STRENGTH / OMEGA**2  # Force balance at constant applied field.


def spectral_pin(cutoff: float) -> tuple[float, float]:
    """Integrate the complex response on both sides of the cutoff independently."""

    def integrand(w):
        chi = STRENGTH / (OMEGA**2 - w**2 - 1j * GAMMA * w)
        return 2 * chi.imag / (math.pi * w)

    def integral(lo, hi):
        value, error = quad(integrand, lo, hi, epsabs=1e-13, epsrel=1e-13)
        if not (math.isfinite(value) and 0 <= error <= 1e-12):
            raise ArithmeticError(f"Unresolved integral on [{lo}, {hi}]: {value} ± {error}")
        return value

    # The adaptive rules sample the interior, so no zero-frequency limit is shared.
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        band = integral(0, cutoff)
        tail = integral(cutoff, math.inf)
    if not math.isclose(band + tail, STATIC, rel_tol=0, abs_tol=1e-12):
        raise ArithmeticError(f"Spectral sum {band + tail} disagrees with static response {STATIC}")
    return band, tail


if __name__ == "__main__":
    print(json.dumps({"static": STATIC, "band_tail": {w: spectral_pin(w) for w in (6, 12)}}, allow_nan=False))
