"""Regression and limit checks for the full thermal impurity trace."""

import unittest
from math import exp

import numpy as np
from density import impurity_density
from numpy.testing import assert_allclose
from pin import cold_reference, reference
from scipy.special import expit

ATOL = 2e-12

# Offline pin.py, NumPy 2.6.0 and SciPy 1.18.1. Each row gives
# (beta, U, epsilon_b, V) and the Lehmann fields n and D_by_spin[0].
PINS = {
    (3, 2, 0.7, 0.45): (1.0055313837767947, 0.06891284652922375),
    (3, 2, 0, 0.45): (1.0, 0.07997370314366771),
    (3, 2, 0.7, 0): (1.0, 0.023712936588783387),
    (3, 0, 0.7, 0.45): (1.0870767661126726, 0.2954339738554966),
}


class ImpurityDensity(unittest.TestCase):
    def test_thermal_trace_against_both_pins(self):
        for args, expected in PINS.items():
            with self.subTest(parameters=args):
                n, pair = impurity_density(*args)
                assert_allclose((n, pair), expected, rtol=0, atol=ATOL)
                assert max(0, n - 1) - ATOL <= pair <= n / 2 + ATOL

                pin = reference(*args)
                assert_allclose(pin["n"], n, rtol=0, atol=ATOL)
                assert_allclose(pin["n_by_spin"], [n / 2] * 2, rtol=0, atol=ATOL)
                assert_allclose(pin["D_by_spin"], [pair] * 2, rtol=0, atol=ATOL)
                assert_allclose(pin["abs_error_G"], np.zeros(3), rtol=0, atol=ATOL)

                derivatives = pin["derivatives"]
                assert [row["h"] for row in derivatives] == [0.001, 0.0005]
                for row in derivatives:
                    with self.subTest(step=row["h"]):
                        assert_allclose((row["n"], row["D"]), (n, pair), rtol=0, atol=1e-8)
                        assert abs(row["dF_dU"] - pair) > 0.1

    def test_atomic_limit_excludes_factorized_pair(self):
        for beta, u, epsilon_b in [(3, 2, 0.7), (1e6, 2e-6, -10), (1e6, 2e-6, 0)]:
            with self.subTest(beta=beta, u=u, epsilon_b=epsilon_b):
                n, pair = impurity_density(beta, u, epsilon_b, 0)
                exact = 0.5 / (1 + exp(beta * u / 2))
                assert_allclose((n, pair), (1, exact), rtol=0, atol=ATOL)
                assert abs((n / 2) ** 2 - exact) > 0.1

    def test_noninteracting_fermi_projection(self):
        for beta, epsilon_b, v in [(3, 0.7, 0.45), (1e6, 10, 0.003), (1e6, -10, 0.003)]:
            with self.subTest(beta=beta, epsilon_b=epsilon_b, v=v):
                levels, orbitals = np.linalg.eigh([[0, v], [v, epsilon_b]])
                filling = orbitals[0] ** 2 @ expit(-beta * levels)
                n, pair = impurity_density(beta, 0, epsilon_b, v)
                assert_allclose((n, pair), (2 * filling, filling**2), rtol=0, atol=ATOL)
                assert_allclose(pair, (n / 2) ** 2, rtol=0, atol=ATOL)

    def test_cold_attractive_impurity_off_symmetry(self):
        # Direct thermal matrix exponential at 50 and 75 decimal digits.
        for epsilon_b, expected in [
            (1e-8, (1.0010521471800873, 0.5005260463176403)),
            (-1e-8, (0.9989478528199128, 0.49947389913755313)),
        ]:
            with self.subTest(epsilon_b=epsilon_b):
                args = (1e6, -10, epsilon_b, 0.001)
                for precision in (50, 75):
                    assert_allclose(cold_reference(*args, precision), expected, rtol=0, atol=ATOL)
                assert_allclose(impurity_density(*args), expected, rtol=0, atol=ATOL)

    def test_cold_particle_hole_symmetry(self):
        n, attractive = impurity_density(1e6, -10, 0, 0.001)
        _, repulsive = impurity_density(1e6, 10, 0, 0.001)
        # Transforming only the down spin reverses U and maps D to n_up - D.
        assert_allclose((n, attractive + repulsive), (1, 0.5), rtol=0, atol=ATOL)

    def test_cold_atom_keeps_common_normalization(self):
        # The unshifted ground-state Boltzmann weight overflows float64.
        assert_allclose(impurity_density(2000, 2, -1, 0), (1, 0), rtol=0, atol=ATOL)

    def test_invalid_parameters(self):
        for beta in (0, -1):
            with np.testing.assert_raises(ValueError):
                impurity_density(beta, 2, 0.7, 0.45)
        for index in range(4):
            for invalid in (np.nan, np.inf, -np.inf, 1j, True, [1]):
                args = [3, 2, 0.7, 0.45]
                args[index] = invalid
                with self.subTest(args=args), np.testing.assert_raises(ValueError):
                    impurity_density(*args)
