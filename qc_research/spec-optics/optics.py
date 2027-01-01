"""Length-gauge absorption for finite, real, closed-shell Γ singlet TDA roots."""

import math
from decimal import Context, Decimal, localcontext
from fractions import Fraction

import numpy as np
from fixtures.bse.bse import real

BRIGHT_THRESHOLD = 1e-10


def _exact_projection(coefficients, axis):
    return math.sumprod(map(Fraction, coefficients), map(Fraction, axis))


def _exact_strength(energy, root, axes):
    coefficients = root.tolist()
    squared = sum(_exact_projection(coefficients, axis) ** 2 for axis in axes)
    return 4 * Fraction(energy) * squared / 3


def spectrum(energies, vectors, dipoles, grid, *, eta=0.005):
    """Project spatial pair dipoles (bohr) onto isolated TDA roots.

    Energies, sample grid and Lorentzian half-width eta are in Ha. The
    orthonormal columns of vectors and the three columns of dipoles share
    the fixture's (occupied, virtual) row order. Return dimensionless
    strengths, a bright mask, first bright energy (Ha or None), and a
    density (Ha^-1) sampled in grid order. A line of strength f contributes
    f / (pi * eta) at its center, even below the brightness threshold.
    Broadening retains the scale of a stick even when its returned
    strength rounds to zero. Brightness uses the strict cutoff before
    rounding, so a reported strength of 1e-10 can have either label.
    """
    energies, vectors = real(energies), real(vectors)
    dipoles = real(dipoles)
    grid, eta = real(grid), real(eta)
    if energies.ndim != 1 or not energies.size or energies[0] <= 0 or np.any(np.diff(energies) <= 0):
        raise ValueError("expected positive, strictly increasing excitation energies")
    if vectors.ndim != 2 or vectors.shape[1] != energies.size or vectors.shape[0] < energies.size:
        raise ValueError("expected one column per root and at least as many transitions as roots")
    if dipoles.shape != (vectors.shape[0], 3):
        raise ValueError("expected three Cartesian dipoles per transition")
    if grid.ndim != 1 or eta.ndim != 0 or eta <= 0:
        raise ValueError("expected a one-dimensional energy grid and a positive scalar half-width")

    # Native floats select sumprod's extended-precision products and sums.
    # For normalized roots, sqrt(T) * max|D| bounds the absolute term sum.
    # Exclude zero axes so a zero projection on a remaining axis needs
    # an exact check even when the cancellation bound also rounds to zero.
    axes = [axis for axis in dipoles.T.tolist() if any(axis)]
    guard = math.sqrt(math.ulp(1.0))
    factor = math.sqrt(len(dipoles)) * guard
    limits = [max(map(abs, axis)) * factor for axis in axes]
    projections = np.zeros((energies.size, 3))
    for i, root in enumerate(vectors.T):
        coefficients = root.tolist()
        for j, axis in enumerate(axes):
            moment = math.sumprod(coefficients, axis)
            if not math.isfinite(moment) or abs(moment) <= limits[j]:
                moment = float(_exact_projection(coefficients, axis))
            projections[i, j] = moment

    # Scale all three components together so a small squared moment
    # survives multiplication by the energy.
    _, moment_exp = np.frexp(np.max(np.abs(projections), axis=1))
    scaled = np.ldexp(projections, -moment_exp[:, None])
    energy_frac, energy_exp = np.frexp(energies)
    # Sum the three rounded squares independently of axis order.
    norm_squared = np.fromiter((math.fsum(row) for row in scaled**2), dtype=float)
    strength_frac, strength_exp = np.frexp((4 / 3) * energy_frac * norm_squared)
    strength_exp += energy_exp + 2 * moment_exp
    # At either end of the binary64 range, rounding twice can change
    # a subnormal stick or push a finite strength up to 2^1024.
    bounds = np.finfo(float)
    at_limit = (strength_exp <= bounds.minexp) | (strength_exp >= bounds.maxexp)
    if axes:
        # A projection of half a spacing can still produce a peak.
        at_limit |= strength_frac == 0
    strengths = np.zeros_like(energies)
    np.ldexp(strength_frac, strength_exp, out=strengths, where=~at_limit)
    bright = strengths > BRIGHT_THRESHOLD
    # Revisit close calls from the original operands. Even a correctly
    # rounded projection or strength can erase the sign of f - 10^-10.
    near = np.isclose(strengths, BRIGHT_THRESHOLD, rtol=guard, atol=0)
    for i in np.flatnonzero(near | at_limit):
        exact = _exact_strength(energies[i], vectors[:, i], axes)
        if at_limit[i]:
            strengths[i] = float(exact)
            # Derive the scale from the exact ratio. Even the projection
            # can round to zero while the broadened peak is representable.
            exponent = exact.numerator.bit_length() - exact.denominator.bit_length()
            strength_exp[i] = exponent
            strength_frac[i] = float(exact / (Fraction(2) ** exponent))
        bright[i] = exact > Fraction(str(BRIGHT_THRESHOLD))
    onset = float(energies[bright.argmax()]) if bright.any() else None

    absorption = np.zeros_like(grid)
    width_frac, width_exp = np.frexp(eta)
    _, grid_exp = np.frexp(np.maximum(np.abs(grid), eta))
    density_exp = np.zeros_like(grid_exp)
    for energy, exponent, weight_frac, weight_exp in zip(
        energies, energy_exp, strength_frac, strength_exp, strict=True
    ):
        if weight_frac == 0:
            continue
        # Scale before subtraction so even opposite-sign samples fit.
        scale = np.maximum(grid_exp, exponent)
        delta = np.ldexp(grid, -scale) - np.ldexp(energy, -scale)
        # At resonance delta stays zero under any scaling. Use the width
        # alone to keep its square representable even at the narrowest peak.
        scale[grid == energy] = width_exp
        denominator = delta**2 + np.ldexp(eta, -scale) ** 2
        numerator = weight_frac * width_frac / np.pi
        line_frac, line_exp = np.frexp(numerator / denominator)
        line_exp += weight_exp + width_exp - 2 * scale

        # Keep one exponent per sample. Even the first line may be too
        # small to represent on its own, so start at that line's scale.
        common = np.where(absorption == 0, line_exp, np.maximum(density_exp, line_exp))
        absorption = np.ldexp(absorption, density_exp - common) + np.ldexp(line_frac, line_exp - common)
        density_exp = common

    # The scaled sum can exceed one even when each line fits. Check
    # its full exponent before rescaling, then revisit only large samples.
    _, sum_exp = np.frexp(absorption)
    large = density_exp + sum_exp >= bounds.maxexp
    np.ldexp(absorption, density_exp, out=absorption, where=~large)
    if large.any():
        with localcontext(Context(prec=50)):
            pi = Decimal("3.1415926535897932384626433832795028841971693993751")
            width = Decimal(eta.item())
            width_squared = width**2
            lines = []
            for energy, root in zip(energies, vectors.T, strict=True):
                exact = _exact_strength(energy, root, axes)
                lines.append((Decimal(energy), Decimal(exact.numerator) / exact.denominator))
            for i in np.flatnonzero(large):
                w = Decimal(grid[i])
                total = sum(weight / ((w - energy) ** 2 + width_squared) for energy, weight in lines)
                absorption[i] = float(total * width / pi)
    return {"strengths": strengths, "bright": bright, "first_bright_Ha": onset, "absorption_per_Ha": absorption}
