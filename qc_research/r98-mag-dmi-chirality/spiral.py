"""Planar unit spins on an open chain with directed nearest-neighbor bonds."""

import cmath
from decimal import Context, Decimal, localcontext
from itertools import pairwise
from math import fsum, isfinite, sin

# 2π = 32 atan(1/5) - 8 atan(1/239) (Machin). Even a binary64 angle
# with 309 integer digits leaves over 50 digits for the wrapped gap.
_TURN = Decimal(
    "6.28318530717958647692528676655900576839433879875021164194988918461563281257241799725606965"
    "0684234135964296173026564613294187689219101164463450718816256962234900568205403877042211119"
    "2892458979098607639288576219513318668922569512964675735663305424038182912971338469206972209"
    "08653296426787214520498282547449174013212631176349763041841925658508183430728735785180720"
)


def _validate(bonds, *values):
    if not isinstance(bonds, int) or isinstance(bonds, bool) or bonds <= 0:
        raise ValueError("bonds must be a positive integer")
    if not all(map(isfinite, values)):
        raise ValueError("angles and energies must be finite")


def spiral_energy(bonds: int, exchange: float, dmi: float, twist: float, phase: float = 0.0) -> float:
    """Sum the chain energy in meV for J, D in meV and angles in radians."""
    _validate(bonds, exchange, dmi, twist, phase)
    phase = cmath.phase(cmath.rect(1, phase))
    twist = cmath.phase(cmath.rect(1, twist))
    spins = (cmath.rect(1, phase + n * twist) for n in range(bonds + 1))
    # The real and imaginary parts are the dot product and signed area.
    products = (left.conjugate() * right for left, right in pairwise(spins))
    return fsum(-exchange * z.real + dmi * z.imag for z in products)


def extract_dmi(bonds: int, first: tuple[float, float], second: tuple[float, float]) -> float:
    """Recover signed D in meV per bond from two (radians, total meV) pairs."""
    q1, e1 = first
    q2, e2 = second
    _validate(bonds, q1, e1, q2, e2)
    if q1 != -q2:
        # Reduce the sum of the represented angles before rounding to binary64.
        with localcontext(Context(prec=362)):
            total = Decimal(float(q1)) + Decimal(float(q2))
            if abs(total.remainder_near(_TURN)) > Decimal("1e-12"):
                raise ValueError("twists must be opposite modulo 2π")
    s1, s2 = sin(q1), sin(q2)
    if min(abs(s1), abs(s2)) <= 1e-8:
        raise ValueError("near-collinear twists cannot resolve D")
    delta = e1 - e2
    denominator = bonds * (s1 - s2)
    if not isfinite(delta):
        delta = e1 / 2 - e2 / 2
        denominator /= 2
    return delta / denominator
