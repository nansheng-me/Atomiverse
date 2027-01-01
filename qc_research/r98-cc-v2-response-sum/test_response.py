"""CPU response tests and independent full-CI curvature regression."""

import json
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from response import solve

# PySCF 2.15.1, NumPy 2.6.0. From the checkout root with the runner's Python:
# "$py" -B qc_research/r98-cc-v2-response-sum/pin.py
# chi_per_eV_by_step_eV["0.005"] = -E''(0) for (t, U, b) in eV.
PINS = {
    (1, 0, 0): 1.9999999994061803,
    (1, 4, 0): 0.24264068709552628,
    (1, 4, 0.6): 0.2971076274194129,
}


class DimerResponse(unittest.TestCase):
    def test_full_ci_curvature(self):
        output = subprocess.check_output([sys.executable, "-B", Path(__file__).with_name("pin.py")], text=True)
        records = [json.loads(line) for line in output.splitlines()]
        np.testing.assert_equal(sorted((r["t_eV"], r["U_eV"], r["b_eV"]) for r in records), sorted(PINS))
        for row in records:
            inputs = row["t_eV"], row["U_eV"], row["b_eV"]
            with self.subTest(inputs=inputs):
                steps = row["chi_per_eV_by_step_eV"]
                fine = steps["0.005"]
                np.testing.assert_allclose(fine, steps["0.01"], rtol=0, atol=2e-8)
                np.testing.assert_allclose(fine, PINS[inputs], rtol=0, atol=5e-9)
                spectrum = solve(*inputs)
                np.testing.assert_allclose(
                    spectrum.energies[0], row["energy_eV_by_field_eV"]["0.0"], rtol=0, atol=1e-12
                )
                chi = spectrum.contributions().sum()
                np.testing.assert_allclose(chi, PINS[inputs], rtol=0, atol=5e-9)
                np.testing.assert_allclose(chi, fine, rtol=0, atol=5e-9)

    def test_noninteracting_curvature(self):
        # Both spins occupy the lower orbital, E(F) = -2 sqrt(t² + F²).
        for t in (1.0, 2.5):
            with self.subTest(t=t):
                np.testing.assert_allclose(solve(t, 0, 0).contributions().sum(), 2 / t, rtol=0, atol=1e-12)

    def test_similarity_and_paired_eigenvectors(self):
        identity = np.eye(3)
        for inputs in (*PINS, (0.001, 12, 6)):
            with self.subTest(inputs=inputs):
                s = solve(*inputs)
                residuals = {
                    "inverse": s.s_minus @ s.s_plus - identity,
                    "reference": s.h_bar[:, 0] - s.energies[0] * identity[:, 0],
                    "right": s.h_bar @ s.kets - s.kets * s.energies,
                    "left": s.bras @ s.h_bar - s.energies[:, None] * s.bras,
                    "overlaps": s.bras @ s.kets - identity,
                    "closure": s.kets @ s.bras - identity,
                }
                for name, residual in residuals.items():
                    np.testing.assert_allclose(residual, 0, rtol=0, atol=1e-12, err_msg=name)

    def test_biased_transitions_survive_reciprocal_rescaling(self):
        s = solve(1, 4, 0.6)
        terms = s.contributions()
        np.testing.assert_equal(terms.shape, (2,))
        np.testing.assert_array_less(1e-12, terms)
        scale = np.array([2.0, -0.5, 3.0j])
        scaled = replace(s, bras=s.bras / scale[:, None], kets=s.kets * scale)
        np.testing.assert_allclose(scaled.contributions(), terms, rtol=0, atol=1e-12)

    def test_right_adjoint_fails_for_interacting_dimer(self):
        inputs = (1, 4, 0)
        s = solve(*inputs)
        wrong = replace(s, bras=s.kets.conj().T)
        np.testing.assert_array_less(0.1, np.max(np.abs(wrong.bras @ wrong.kets - np.eye(3))))
        np.testing.assert_array_less(0.1, abs(wrong.contributions().sum() - PINS[inputs]))

    def test_invalid_parameters_and_unresolved_roots(self):
        for inputs in ((0, 4, 0), (1, np.nan, 0), (1, 4, np.inf), (1e-10, 4, 0)):
            with self.subTest(inputs=inputs), np.testing.assert_raises(ValueError):
                solve(*inputs)

    def test_zero_excitation_gap(self):
        s = solve(1, 0, 0)
        with np.testing.assert_raises_regex(ValueError, "positive"):
            replace(s, energies=np.array([-2, -2, 2])).contributions()
