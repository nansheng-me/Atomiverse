"""CPU size consistency and a re-solved truncated-CI counterexample."""

import unittest
from math import inf, isfinite, nan
from unittest.mock import patch

import numpy as np
from cc_size import _project, calc_energy
from pin import CONTROL_FLOOR, ENERGY_ATOL, ORACLE_ATOL, A, B, dimer_hamiltonian, reference
from scipy.optimize import OptimizeResult


def assert_additive(ea, eb, eab):
    np.testing.assert_allclose(eab - ea - eb, 0.0, atol=ENERGY_ATOL, rtol=0, err_msg="Disconnected energy defect")


class PairDoublesTest(unittest.TestCase):
    def test_oracle_pins(self):
        # pin.py, NumPy 2.6.0, gap_coupling A and B, JSON energies in Ha.
        expected = (-0.25, -0.15, -0.4000000000000001)
        np.testing.assert_allclose(reference(A, B), expected, atol=ORACLE_ATOL, rtol=0)

    def test_projection_away_from_solution(self):
        # Compare every row before cancellation at the root can hide a missing product.
        ta, tb = -0.4, 0.2
        c = np.array([1, tb, ta, ta * tb])
        y = dimer_hamiltonian(A, B) @ c
        energy, residuals = _project((ta, tb), A, B)
        np.testing.assert_allclose(energy, y[0], rtol=0, atol=ORACLE_ATOL)
        np.testing.assert_allclose(residuals, (y - y[0] * c)[[2, 1, 3]], rtol=0, atol=ORACLE_ATOL)

    def test_disconnected_energies(self):
        for a, b in (
            (A, B),
            (B, A),
            (A, (B[0], 0.0)),
            ((0.0001, 0.0001), (0.0001, 2.0)),
            (np.array([1, 1], dtype=np.uint8), (1, 0)),
            ((0.5, -0.0001), (0.0001, -2.0)),
        ):
            with self.subTest(a=a, b=b):
                ea, eb, eab = reference(a, b)
                np.testing.assert_allclose(eab - ea - eb, 0.0, atol=ORACLE_ATOL, rtol=0)
                energies = calc_energy(a), calc_energy(b), calc_energy(a, b)
                np.testing.assert_allclose(energies, (ea, eb, eab), atol=ENERGY_ATOL, rtol=0)
                assert_additive(*energies)

    def test_reject_excited_fragment(self):
        # Exact eigenstate with E = -2 + 1 Ha and zero residuals, but A is excited.
        excited = OptimizeResult(success=True, x=np.array([0.5, 2.0]))
        with patch("cc_size.root", return_value=excited), np.testing.assert_raises_regex(RuntimeError, "ground state"):
            calc_energy((6, -4), A)

    def test_missing_product_breaks_additivity(self):
        ea, eb, _ = reference(A, B)
        truncated = np.linalg.eigvalsh(dimer_hamiltonian(A, B)[:3, :3])[0]
        defect = truncated - ea - eb
        if not isfinite(defect) or abs(defect) <= CONTROL_FLOOR:
            self.fail(f"Expected a finite truncation defect above {CONTROL_FLOOR} Ha, got {defect}")
        with np.testing.assert_raises_regex(AssertionError, "Disconnected energy defect"):
            assert_additive(ea, eb, truncated)

    def test_reject_invalid_fragment(self):
        for fragment in ((0.0, 0.1), (-1.0, 0.1), (inf, 0.1), (1.0, nan)):
            for solve in (calc_energy, reference, dimer_hamiltonian):
                with (
                    self.subTest(solve=solve, fragment=fragment),
                    np.testing.assert_raises_regex(ValueError, "finite positive gap"),
                ):
                    solve(A, fragment)

    def test_reject_complex_coupling(self):
        for solve in (calc_energy, reference, dimer_hamiltonian):
            with self.subTest(solve=solve), np.testing.assert_raises_regex(ValueError, "real gap and coupling"):
                solve(A, (1, np.complex128(1 + 1j)))
