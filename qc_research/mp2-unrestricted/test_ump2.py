"""Asymmetric occupied and virtual spaces in the opposite-spin UMP2 sum."""

import json
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from pin import dense_energy
from ump2 import opposite_spin_energy

PIN = json.loads(Path(__file__).with_name("h2o_plus.json").read_text())
ALPHA, BETA = PIN["eps_Ha"]
NA, NB = PIN["nocc"]
BLOCK = np.array(PIN["ovOV_Ha"])
REFERENCE = PIN["e_corr_os_Ha"]
ATOL = 1e-12


class TestOppositeSpinEnergy(unittest.TestCase):
    def test_water_cation_regression(self):
        assert (NA, NB) == (5, 4)
        assert (len(ALPHA) - NA, len(BETA) - NB) == (2, 3)
        assert BLOCK.shape == (5, 2, 4, 3)
        assert np.isfinite(REFERENCE) and REFERENCE < 0
        energy = opposite_spin_energy(ALPHA, BETA, NA, NB, BLOCK)
        dense = dense_energy(PIN)
        assert np.isfinite(energy) and np.isfinite(dense)
        np.testing.assert_allclose([energy, dense], REFERENCE, atol=ATOL, rtol=0, equal_nan=False)

    def test_spin_interchange(self):
        energy = opposite_spin_energy(BETA, ALPHA, NB, NA, BLOCK.transpose(2, 3, 0, 1))
        np.testing.assert_allclose(energy, REFERENCE, atol=ATOL, rtol=0, equal_nan=False)

    def test_one_coupled_determinant(self):
        # Last occupied α and last virtual β give excitation costs 3 and 7 Ha.
        block = np.zeros((2, 1, 1, 3))
        block[1, 0, 0, 2] = 0.75
        energy = opposite_spin_energy([-3, -1, 2], [-2, 1, 3, 5], 2, 1, block)
        np.testing.assert_allclose(energy, -(0.75**2) / (3 + 7), atol=1e-14, rtol=0, equal_nan=False)

    def test_small_positive_excitation_gap(self):
        alpha = [-1.0, -0.5, -0.4999999]
        beta = [-0.5, -0.4999998, -0.25]
        block = np.zeros((2, 1, 1, 2))
        block[1, 0, 0, 0] = 0.0001
        record = {"nocc": [2, 1], "eps_Ha": [alpha, beta], "ovOV_Ha": block, "axes": "i,a,J,B"}

        # The occupied pair sums to -1 Ha. Round only the final energy.
        gap = Fraction(alpha[2]) + Fraction(beta[1]) + 1
        expected = float(-(Fraction(0.0001) ** 2) / gap)
        energy = opposite_spin_energy(alpha, beta, 2, 1, block)
        np.testing.assert_allclose([energy, dense_energy(record)], expected, atol=ATOL, rtol=0, equal_nan=False)

    def test_missing_extra_alpha_occupation_fails_pin(self):
        truncated = BLOCK.copy()
        truncated[NA - 1] = 0
        energy = opposite_spin_energy(ALPHA, BETA, NA, NB, truncated)
        assert np.isfinite(energy) and abs(energy - REFERENCE) > 100 * ATOL
        with np.testing.assert_raises(AssertionError):
            np.testing.assert_allclose(energy, REFERENCE, atol=ATOL, rtol=0, equal_nan=False)

    def test_reject_swapped_axes(self):
        with np.testing.assert_raises(ValueError):
            opposite_spin_energy(ALPHA, BETA, NA, NB, BLOCK.swapaxes(1, 2))

    def test_reject_invalid_gaps(self):
        for virtual in (0.0, -1.0):
            with np.testing.assert_raises(ValueError):
                opposite_spin_energy([-2, 1], [0, virtual], 1, 1, np.ones((1, 1, 1, 1)))

    def test_reject_invalid_occupations(self):
        for count in (True, 1.0, 0, -1, 2):
            with np.testing.assert_raises(ValueError):
                opposite_spin_energy([-1, 1], [-1, 1], count, 1, np.ones((1, 1, 1, 1)))

    def test_reject_invalid_energies(self):
        for energies in ([-1, np.nan], [-np.inf, 1], [-1, 1j], [[-1, 1]]):
            with np.testing.assert_raises(ValueError):
                opposite_spin_energy(energies, [-1, 1], 1, 1, np.ones((1, 1, 1, 1)))

    def test_reject_invalid_integrals(self):
        for value in (np.inf, np.nan, 1j):
            with np.testing.assert_raises(ValueError):
                opposite_spin_energy([-1, 1], [-1, 1], 1, 1, np.full((1, 1, 1, 1), value))

    def test_reject_overflow(self):
        with np.testing.assert_raises(FloatingPointError):
            opposite_spin_energy([-1, 1], [-1, 1], 1, 1, np.full((1, 1, 1, 1), 1e200))
