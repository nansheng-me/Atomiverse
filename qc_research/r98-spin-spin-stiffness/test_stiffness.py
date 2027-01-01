"""Twist regression against an independent free-fermion pin process."""

import json
import subprocess
import sys
import unittest
from collections import Counter
from itertools import pairwise
from math import cos, fsum, pi, sin
from pathlib import Path

import numpy as np
from xx_ring import _sector, ground_states, stiffness

# python -B qc_research/r98-spin-spin-stiffness/pin.py
# Zero-twist (E, rho) from the occupied levels and L E''(0) = 1 / [L sin(pi/L)].
PINS = {
    4: (-1.4142135623730951, 0.3535533905932738),
    6: (-2.0, 0.33333333333333337),
    8: (-2.6131259297527536, 0.32664074121909414),
}
STEPS = (0.20, 0.10, 0.05)
TWISTS = (0.0, *(phi for h in STEPS for phi in (h, -h)))
ENERGY_TOL = 1e-12


class SpinRingTests(unittest.TestCase):
    def test_open_chain_and_seam(self):
        block, rows, cols = _sector(4, 1)
        chain = np.diag([0.5] * 3, 1)
        np.testing.assert_array_equal(block, chain + chain.T)
        np.testing.assert_equal((rows, cols), ([3], [0]))
        for n in (0, 4):
            block, rows, cols = _sector(4, n)
            np.testing.assert_array_equal(block, [[0]])
            np.testing.assert_equal((rows, cols), ([], []))

    def test_reject_invalid_stencils(self):
        for length, twists in [(2, TWISTS), (5, TWISTS), (4, []), (4, [float("nan")])]:
            with self.subTest(length=length, twists=twists), np.testing.assert_raises(ValueError):
                ground_states(length, twists)
        for h in (0, -0.1, float("inf")):
            with self.subTest(h=h), np.testing.assert_raises(ValueError):
                stiffness(4, {}, h)


class StiffnessRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states = {length: ground_states(length, TWISTS) for length in PINS}

    def test_fermion_energies_and_filling(self):
        command = [sys.executable, "-B", str(Path(__file__).with_name("pin.py"))]
        records = [json.loads(line) for line in subprocess.check_output(command, text=True).splitlines()]
        expected = Counter((length, phi) for length in PINS for phi in TWISTS)
        assert Counter((r["L"], r["phi"]) for r in records) == expected
        for record in records:
            length, phi = record["L"], record["phi"]
            with self.subTest(length=length, phi=phi):
                energy, n = self.states[length][phi]
                np.testing.assert_equal(n, length // 2)
                np.testing.assert_equal(record["N"], n)
                np.testing.assert_equal(record["parity"], "odd" if n % 2 else "even")
                np.testing.assert_equal(record["J"], 1)
                np.testing.assert_allclose(record["rho"], PINS[length][1], rtol=0, atol=1e-15)
                np.testing.assert_allclose(energy, record["energy"], rtol=0, atol=ENERGY_TOL)
                np.testing.assert_allclose(energy, self.states[length][-phi][0], rtol=0, atol=ENERGY_TOL)
                if phi == 0:
                    np.testing.assert_allclose(energy, PINS[length][0], rtol=0, atol=ENERGY_TOL)

    def test_quadratic_convergence(self):
        for length, (_, rho) in PINS.items():
            with self.subTest(length=length):
                estimates = [stiffness(length, self.states[length], h) for h in STEPS]
                errors = []
                for h, estimate in zip(STEPS, estimates, strict=True):
                    x = h / (2 * length)
                    np.testing.assert_allclose(estimate, rho * (sin(x) / x) ** 2, rtol=0, atol=2e-10)
                    errors.append(rho - estimate)
                assert errors[-1] > 0
                for coarse, fine in pairwise(errors):
                    assert coarse > fine
                    assert 3.99 <= coarse / fine <= 4.01
                extrapolated = (4 * estimates[2] - estimates[1]) / 3
                assert abs(extrapolated - rho) < 1e-9

    def test_opposite_boundary_fails_energy_check(self):
        for length, states in self.states.items():
            with self.subTest(length=length):
                n = length // 2
                wrong_delta = pi if n % 2 else 0
                levels = sorted(cos((2 * pi * m + wrong_delta) / length) for m in range(length))
                wrong_energy = fsum(levels[:n])
                energy = states[0][0]
                assert abs(energy - wrong_energy) > 0.1
                with np.testing.assert_raises(AssertionError):
                    np.testing.assert_allclose(energy, wrong_energy, rtol=0, atol=ENERGY_TOL)
