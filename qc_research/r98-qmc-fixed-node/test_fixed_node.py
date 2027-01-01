"""Check the projector against the two outermost Hermite nodes."""

import unittest

import numpy as np
from fixed_node import project
from pin import sine_energy
from scipy.special import hermite

# H1 = 2x and H2 = 4x^2 - 2 have no more roots to the right of these walls.
POCKETS = ((0.0, 1.5), (1 / np.sqrt(2), 2.5))


def assert_energy(energy, exact):
    assert abs(energy - exact) < 2e-5, (energy, exact)


class FixedNodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = [(wall, exact, project(wall)) for wall, exact in POCKETS]

    def test_sine_pin(self):
        for wall, exact in POCKETS:
            for modes in (64, 128):
                with self.subTest(wall=wall, modes=modes):
                    assert abs(sine_energy(wall, modes) - exact) < 1e-9

    def test_pocket_ground_state(self):
        for n, (wall, exact, result) in enumerate(self.cases, 1):
            with self.subTest(wall=wall):
                np.testing.assert_array_equal(result.x, wall + np.arange(1025) / 128)
                np.testing.assert_array_equal(result.psi[[0, -1]], [0, 0])
                assert np.all(result.psi[1:-1] > 0)
                assert abs(np.linalg.norm(result.psi) - 1) < 1e-13
                shape = hermite(n)(result.x) * np.exp(-(result.x**2) / 2)
                assert abs(result.psi @ shape) / np.linalg.norm(shape) > 0.99999999
                assert result.initial_energy > result.energy
                u = result.psi[1:-1]
                kinetic = -0.5 * np.diff(result.psi, n=2) * 128**2
                defect = kinetic + (result.x[1:-1] ** 2 / 2 - result.energy) * u
                assert abs(np.linalg.norm(defect) - result.residual) < 1e-11
                assert result.residual < 1e-7
                assert_energy(result.energy, exact)

    def test_odd_continuation(self):
        _, _, right = self.cases[0]
        x = np.r_[-right.x[:0:-1], right.x]
        odd = np.r_[-right.psi[:0:-1], right.psi] / np.sqrt(2)
        exact = x * np.exp(-(x**2) / 2)
        assert odd @ exact / np.linalg.norm(exact) > 0.99999999

    def test_node_bias(self):
        (_, origin_exact, origin), (_, _, shifted) = self.cases
        assert abs(shifted.energy - origin.energy - 1.0) < 3e-5
        with np.testing.assert_raises(AssertionError):
            assert_energy(shifted.energy, origin_exact)

    def test_second_order_grid_convergence(self):
        for wall, exact, fine in self.cases:
            with self.subTest(wall=wall):
                coarse = project(wall, h=1 / 64)
                ratio = abs(coarse.energy - exact) / abs(fine.energy - exact)
                assert 3.5 < ratio < 4.5

    def test_domain_and_time_step(self):
        for wall, _, fine in self.cases:
            for change in ({"length": 9}, {"dt": 0.05, "steps": 240}):
                with self.subTest(wall=wall, change=change):
                    other = project(wall, **change)
                    assert abs(other.energy - fine.energy) < 1e-8
                    assert other.residual < 1e-7

    def test_invalid_grid_or_time(self):
        for change in ({"h": 0}, {"h": 0.3}, {"h": 8}, {"dt": 0}, {"steps": 0}):
            with self.subTest(change=change), np.testing.assert_raises(ValueError):
                project(0.0, **change)
