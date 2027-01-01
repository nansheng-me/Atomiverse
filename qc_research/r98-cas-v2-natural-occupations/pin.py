#!/usr/bin/env python3
"""Independent Slater determinant reference for one alpha and one beta electron."""

import json
import math

import numpy as np

ATOL = 1e-12


def slater_reference(amplitudes):
    """Apply each spin-preserving substitution and diagonalize the spatial density."""
    m = len(amplitudes)
    coefficients = {
        (1 << i) | (1 << (m + j)): float(value)
        for i, row in enumerate(amplitudes)
        for j, value in enumerate(row)
        if value != 0
    }
    density = np.zeros((m, m))
    for ket, coefficient in coefficients.items():
        occupied = ket
        while occupied:
            removed = occupied & -occupied
            occupied ^= removed
            spin, p = divmod(removed.bit_length() - 1, m)
            intermediate = ket ^ removed
            lower = (ket & (removed - 1)).bit_count()
            for q in range(m):
                created = 1 << (spin * m + q)
                if intermediate & created:
                    continue
                bra = intermediate | created
                parity = lower + (intermediate & (created - 1)).bit_count()
                sign = -1 if parity % 2 else 1
                density[p, q] += sign * coefficient * coefficients.get(bra, 0.0)

    np.testing.assert_allclose(density, density.T, rtol=0, atol=ATOL, equal_nan=False)
    np.testing.assert_allclose(density.trace(), 2, rtol=0, atol=ATOL)
    occupations = np.linalg.eigvalsh(density)[::-1]
    if not np.all((occupations >= -ATOL) & (occupations <= 2 + ATOL)):
        raise ValueError("occupation outside the physical range")
    entropy = math.fsum(-p * math.log(p) for p in occupations / 2 if p > 0)
    return density, occupations, entropy


def cases():
    """Explicit determinant coefficients, independent of any rotation routine."""
    root_two = math.sqrt(2)
    states = {
        "single_pair": np.diag([1.0, 0.0]),
        "delocalized_pair": np.array([[1, 2, -2], [2, 4, -4], [-2, -4, 4]]) / 9,
        "unequal": np.diag([0.8, -0.6]),
        "rotated_unequal": np.array([[-12, 84], [84, 37]]) / 125,
        "open_shell": np.array([[0, 1], [1, 0]]) / root_two,
        "rotated_equal": np.array([[-7, 24], [24, 7]]) / (25 * root_two),
    }
    for delta in (0.01, 0.0001, 0.0):
        states[f"delta_{delta}"] = np.diag([math.sqrt(0.5 + delta), -math.sqrt(0.5 - delta)])
    return states


if __name__ == "__main__":
    results = {}
    for name, amplitudes in cases().items():
        density, occupations, entropy = slater_reference(amplitudes)
        results[name] = {
            "amplitudes": amplitudes.tolist(),
            "density": density.tolist(),
            "occupations": occupations.tolist(),
            "entropy_nats": entropy,
        }
    print(json.dumps({"atol": ATOL, "rtol": 0, "cases": results}, allow_nan=False))
