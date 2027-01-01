"""Check signed dimer amplitudes and distinguish the two stationary roots."""

import math
import unittest
from itertools import product

import numpy as np
from dimer import State, project, solve
from pin import HOPPINGS, RATIOS, reference

ATOL = 1e-12


class DimerTest(unittest.TestCase):
    def assert_ground(self, state, ground):
        expected = State(**ground, residual_over_t=0.0)
        np.testing.assert_allclose(state, expected, rtol=0, atol=ATOL, equal_nan=False)

    def test_ground_against_site_diagonalization(self):
        for t, x in product(HOPPINGS, RATIOS):
            with self.subTest(t=t, x=x):
                state = solve(t, x * t)
                assert all(map(math.isfinite, state))
                self.assert_ground(state, reference(t, x)["ground"])
                assert abs(state.energy_over_t - (x - math.hypot(4, x)) / 2) <= ATOL
                assert abs(state.d) < 1.0
                if x:
                    assert x * state.d < 0.0

    def test_strong_repulsion(self):
        # E/t = -4/x + 16/x³ + O(x⁻⁵). At x = 10¹⁰ the correction is below one ulp.
        x = 1e10
        state = solve(1.0, x)
        assert state.energy_over_t < 0.0
        assert math.isclose(state.energy_over_t, -4e-10, rel_tol=1e-15)
        assert state.residual_over_t == project(x, state.d).residual_over_t

    def test_zero_interaction(self):
        assert solve(0.7, 0.0) == State(0.0, 0.0, 0.0, -2.0, 0.0)

    def test_scale_invariance(self):
        for x in RATIOS:
            with self.subTest(x=x):
                np.testing.assert_allclose(solve(0.7, 0.7 * x), solve(1.0, x), rtol=0, atol=ATOL)

    def test_pinned_ground_pairs(self):
        # pin.py, PySCF 2.15.1 / NumPy 2.6.0, t=1, x=±4, ground.d and ground.energy_over_t
        for x, d, energy in (
            (4.0, -0.4142135623730948, -0.82842712474619),
            (-4.0, 0.41421356237309503, -4.82842712474619),
        ):
            with self.subTest(x=x):
                np.testing.assert_allclose(solve(1.0, x), State(0.0, 0.0, d, energy, 0.0), rtol=0, atol=ATOL)

    def test_upper_singlet_passes_residual_but_fails_ground_comparison(self):
        for t, x in product(HOPPINGS, (4.0, -4.0)):
            with self.subTest(t=t, x=x):
                pin = reference(t, x)
                ground, upper = pin["ground"], pin["upper"]
                trial = project(x, upper["d"])
                assert abs(trial.d + 1.0 / ground["d"]) <= ATOL
                assert abs(trial.residual_over_t) <= ATOL
                assert abs(trial.energy_over_t - upper["energy_over_t"]) <= ATOL
                assert trial.energy_over_t > ground["energy_over_t"] + ATOL
                assert trial.d * ground["d"] < 0.0
                with np.testing.assert_raises(AssertionError):
                    self.assert_ground(trial, ground)

    def test_projection_away_from_a_root(self):
        # H/t = [[0, 2], [2, 4]] maps (1, 1/2) to (1, 4) before exp(-T).
        assert project(4.0, 0.5) == State(0.0, 0.0, 0.5, 1.0, 3.5)

    def test_invalid_parameters(self):
        for t, interaction in (
            (0.0, 1.0),
            (-1.0, 0.0),
            (math.inf, 0.0),
            (math.nan, 0.0),
            (1.0, math.inf),
            (1.0, math.nan),
        ):
            with self.subTest(t=t, interaction=interaction), np.testing.assert_raises(ValueError):
                solve(t, interaction)
