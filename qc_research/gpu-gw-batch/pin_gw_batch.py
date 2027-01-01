"""Offline GW pins from a scalar transition-space Dyson solve and PySCF."""

import json
import sys
from fractions import Fraction

import numpy as np
from scipy.linalg import solve_triangular


def decks():
    """Reproduce the two real models of fixtures/gw/test_gw.py."""
    grid = np.array([1.2, 0.0, 10.0, 0.17, 1.2, 0.4, 2.5])
    yield "two_levels", np.array([-0.5, 0.5]), np.array([[[np.sqrt(5 / 16)]]]), grid

    energies = np.array([-1.1, -0.7, 0.2, 0.3, 0.45])
    factors = np.random.default_rng(92).normal(size=(5, 5, 5)) * 0.09
    factors += factors.swapaxes(1, 2)
    yield "seed_92", energies, factors[:, :2, 2:], grid


def _ratio(value):
    return Fraction(int(value)) if isinstance(value, np.integer) else Fraction(*value.as_integer_ratio())


def _transitions(energies, factors):
    # Convert each value independently, before NumPy can promote mixed integers.
    levels = [_ratio(e) for e in energies]
    factors = np.asarray(factors, dtype=object if isinstance(factors, (list, tuple)) else None)
    _, nocc, nvir = factors.shape
    pairs = [(i, a) for i in range(nocc) for a in range(nvir)]
    gaps = [levels[nocc + a] - levels[i] for i, a in pairs]
    return gaps, np.column_stack([factors[:, i, a] for i, a in pairs])


def scalar_screen(energies, factors, frequencies):
    """Solve a symmetric transition-space Dyson system one frequency at a time."""
    gaps, original = _transitions(energies, factors)
    columns = np.asarray(original, dtype=np.float64)
    frequencies = np.asarray(frequencies, dtype=np.float64)
    d = np.asarray(gaps, dtype=np.float64)
    kernel = columns.T @ columns
    result = np.empty((len(frequencies), len(columns), len(columns)))
    exact = []
    numerator = 2 * np.sqrt(d)
    for f, u in enumerate(frequencies):
        scale = numerator / np.hypot(d, u)
        system = scale[:, None] * kernel * scale
        system[np.diag_indices_from(system)] += 1
        # The smallest eigenvalue is at least one. Use exact arithmetic when
        # the condition bound times machine epsilon exceeds the analytic tolerance.
        if np.linalg.norm(system, ord=np.inf) * np.finfo(float).eps > 2e-15:
            exact.append(f)
            continue
        lower = np.linalg.cholesky(system)
        y = solve_triangular(lower, scale[:, None] * columns.T, lower=True)
        result[f] = -(y.T @ y)
    if exact:
        result[exact] = _exact_screen(gaps, original, frequencies[exact])
    return result


def _exact_screen(gaps, columns, frequencies):
    """Pin small decks and resolve ill-conditioned systems with rational arithmetic."""
    rational = np.frompyfunc(_ratio, 1, 1)
    columns = rational(columns)
    kernel = columns.T @ columns
    slabs = []
    for u in rational(np.asarray(frequencies, dtype=np.float64)):
        # Solve (K - C^-1) X = L^T directly. The matrix is positive definite,
        # so every pivot is nonzero in exact rational elimination.
        system = np.column_stack((kernel, columns.T))
        for t, gap in enumerate(gaps):
            system[t, t] += (u * u + gap * gap) / (4 * gap)
        for t in range(len(gaps)):
            system[t, t:] /= system[t, t]
            multipliers = system[:, t].copy()
            multipliers[t] = 0
            system[:, t:] -= np.outer(multipliers, system[t, t:])
        slabs.append(np.asarray(-columns @ system[:, len(gaps) :], dtype=np.float64))
    return np.stack(slabs)


if __name__ == "__main__":
    import pyscf
    import scipy
    from pyscf.gw.gw_ac import get_rho_response
    from pyscf.gw.utils.gw_np_helper import get_id_minus_pi_inv_minus_id

    versions = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pyscf": pyscf.__version__,
    }
    for name, energies, factors, frequencies in decks():
        reference = _exact_screen(*_transitions(energies, factors), frequencies)
        scalar = scalar_screen(energies, factors, frequencies)
        pinned = np.stack(
            [
                get_id_minus_pi_inv_minus_id(get_rho_response(omega, energies.copy(), factors.copy()))
                for omega in frequencies
            ]
        )
        atol = 2e-15 if name == "two_levels" else 2e-14
        np.testing.assert_allclose(pinned, reference, rtol=0, atol=atol, equal_nan=False)
        np.testing.assert_allclose(scalar, reference, rtol=0, atol=atol, equal_nan=False)
        np.testing.assert_allclose(pinned, scalar, rtol=0, atol=atol, equal_nan=False)
        record = {
            "deck": name,
            "versions": versions,
            "energies_Ha": energies.tolist(),
            "factors_sqrt_Ha": factors.tolist(),
            "frequencies_Ha": frequencies.tolist(),
            "S": pinned.tolist(),
            "scalar_max_error": float(np.max(np.abs(pinned - scalar))),
            "exact_max_error": float(np.max(np.abs(pinned - reference))),
            "atol": atol,
            "rtol": 0,
        }
        print(json.dumps(record, allow_nan=False))
