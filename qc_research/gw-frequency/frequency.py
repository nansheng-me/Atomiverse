"""Imaginary-axis quadrature for a real, single-pole GW model at Γ."""

import numpy as np
from scipy.special import roots_legendre


def _real_array(values):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError("expected real numeric input")
    return np.asarray_chkfinite(array, dtype=np.float64)


def sigma_c(energies, nocc, couplings, probe, *, gap, pole, order=64, scale=0.5):
    """Return the diagonal correlation self-energy at an in-gap probe, in Hartree.

    The first nocc of M energies are occupied. couplings[p, m] connects each
    target p to orbital m. The response is -4 gap / (u² + pole²), where gap
    is the bare transition energy. All dimensional inputs are in Hartree.
    """
    eps = _real_array(energies)
    v = _real_array(couplings)
    if eps.ndim != 1 or v.ndim != 2 or not v.shape[0] or v.shape[1] != eps.size:
        raise ValueError("expected energies[M] and couplings[P, M] with at least one target")
    for name, count in (("nocc", nocc), ("order", order)):
        if isinstance(count, bool) or not isinstance(count, int | np.integer) or count < 1:
            raise ValueError(f"{name} must be a positive integer")
    if nocc >= eps.size:
        raise ValueError("at least one empty orbital is required")

    params = _real_array([probe, gap, pole, scale])
    if params.ndim != 1 or np.any(params[1:] <= 0):
        raise ValueError("expected scalar probe and positive scalar gap, pole and scale")
    probe, gap, pole, scale = params
    if not eps[:nocc].max() < probe < eps[nocc:].min():
        raise ValueError("probe must lie strictly between occupied and empty levels")

    x, weights = roots_legendre(int(order))
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        one_minus_x = 1 - x
        u2 = (scale * (1 + x) / one_minus_x) ** 2
        jacobian = 2 * scale / one_minus_x**2
        # Include the contour minus sign in the weighted response.
        response = weights * jacobian * (4 * gap / np.pi) / (u2 + pole**2)
        delta = probe - eps[:, None]
        propagator = delta / (delta**2 + u2)
        return (v**2) @ (propagator @ response)
