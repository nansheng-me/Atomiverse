"""Projected pair doubles for one or two noninteracting two-state fragments."""

from math import isfinite
from numbers import Real

from scipy.optimize import root

RESIDUAL_ATOL = 1e-12


def _project(t, a, b=None):
    """Apply H to exp(T)|00> and return energy and residuals in amplitude order."""
    da, va = a
    ta = t[0]
    if b is None:
        energy = va * ta
        return energy, (va + da * ta - energy * ta,)

    db, vb = b
    tb = t[1]
    tab = ta * tb
    energy = va * ta + vb * tb
    y10 = va + da * ta + vb * tab
    y01 = vb + db * tb + va * tab
    y11 = va * tb + vb * ta + (da + db) * tab
    return energy, (y10 - ta * energy, y01 - tb * energy, y11 - tab * energy)


def calc_energy(a, b=None):
    """Solve for the ground energy in Ha of one or two real (positive gap, coupling) pairs in Ha."""
    fragments = []
    for fragment in (a,) if b is None else (a, b):
        gap, coupling = fragment
        if not (isinstance(gap, Real) and isinstance(coupling, Real)):
            raise ValueError("Expected real gap and coupling in Ha")
        gap, coupling = float(gap), float(coupling)
        if not (isfinite(gap) and gap > 0 and isfinite(coupling)):
            raise ValueError("Expected a finite positive gap and finite coupling in Ha")
        fragments.append((gap, coupling))

    def projected(t):
        # Only local pair excitations carry independent amplitudes.
        return _project(t, *fragments)[1][: len(t)]

    initial = [-coupling / max(gap, abs(coupling)) for gap, coupling in fragments]
    # MINPACK can stall at roundoff. Restart once with a fresh Jacobian and step bound.
    for _ in range(2):
        result = root(projected, initial, method="hybr", tol=1e-12)
        if result.success:
            break
        initial = result.x
    else:
        raise RuntimeError(f"Pair amplitudes failed to converge: {result.message}")

    energy, residuals = _project(result.x, *fragments)
    if not all(map(isfinite, (*result.x, energy, *residuals))):
        raise RuntimeError("Nonfinite pair solution")
    if max(map(abs, residuals)) > RESIDUAL_ATOL:
        raise RuntimeError(f"Pair residual exceeds {RESIDUAL_ATOL} Ha: {residuals}")
    # Both roots satisfy every residual. Only the lower root has v and t of opposite sign.
    for (_, coupling), amplitude in zip(fragments, result.x, strict=True):
        if coupling and not (amplitude < 0 < coupling or coupling < 0 < amplitude):
            raise RuntimeError("Pair amplitude does not describe the ground state")
    return float(energy)
