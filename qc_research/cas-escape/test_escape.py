"""CPU checks against stationary angles and independently projected FCI energies."""

import unittest
from math import cos, pi, sin
from unittest.mock import patch

import numpy as np
from escape import escape
from numpy.testing import assert_allclose, assert_array_equal, assert_raises_regex
from pin import reference
from scipy.optimize import OptimizeResult, minimize_scalar


class EscapeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = {sigma: reference(sigma) for sigma in (1, -1)}

    def setUp(self):
        self.h = np.diag([0.0, -1.0, 1.0])
        self.b = np.array([[0, 0.5, 0], [0.5, 1, 0], [0, 0, 0]])
        self.seed, self.tangent, self.stable = np.eye(3)

    def test_mirrored_restarts(self):
        for sigma, pin in self.pins.items():
            with self.subTest(sigma=sigma):
                self.b[0, 1] = self.b[1, 0] = sigma / 2
                result = escape(self.h, self.b, self.seed, self.tangent)
                assert_array_equal(self.seed, [1, 0, 0])
                assert_allclose(result.seed_energy, pin["seed_energy"], atol=1e-10, rtol=0)
                assert_allclose(result.slope, 0, atol=1e-7, rtol=0)
                assert_allclose(result.curvature, -2, atol=1e-6, rtol=0)
                assert len(result.branches) == 2
                for branch, expected in zip(result.branches, pin["branches"], strict=True):
                    start = expected["start"]
                    assert_allclose(branch.start, start, atol=1e-7, rtol=0)
                    assert_allclose(branch.start_orbital, [cos(start), sin(start), 0], atol=1e-12, rtol=0)
                    assert_allclose(np.linalg.norm(branch.start_orbital), 1, atol=1e-12, rtol=0)
                    assert_allclose(branch.start_energy, expected["start_energy"], atol=1e-10, rtol=0)
                    assert_allclose(branch.angle, expected["angle"], atol=1e-7, rtol=0)
                    assert_allclose(branch.energy, expected["energy"], atol=1e-10, rtol=0)
                    assert branch.energy < branch.start_energy
                    assert branch.start_energy < result.seed_energy
                theta = pin["angle"]
                assert_allclose(result.angle, theta, atol=1e-7, rtol=0)
                assert_allclose(result.orbital, [cos(theta), sin(theta), 0], atol=1e-7, rtol=0)
                assert_allclose(np.linalg.norm(result.orbital), 1, atol=1e-12, rtol=0)
                assert_allclose(result.energy, pin["energy"], atol=1e-10, rtol=0)
                assert_allclose(result.drop, pin["drop"], atol=1e-10, rtol=0)
                assert result.drop > 1e-10

    def test_constant_shift_preserves_shallow_restarts(self):
        # E(theta) = 2c + b0² - 2**-20 sin²(2 theta). At c = -256 both probes round to the seed.
        for c, b0 in ((0, 0), (-256, 0), (-256, 1)):
            with self.subTest(offset=c, b0=b0):
                b = np.diag([b0, b0 + 2.0**-9, 0])
                h = np.diag([c, c - b0 * 2.0**-9 - 2.0**-19, c + 1])
                result = escape(h, b, self.seed, self.tangent)
                assert_allclose(result.seed_energy, 2 * c + b0**2, atol=1e-12, rtol=0)
                assert_allclose(result.curvature, -(2.0**-17), atol=1e-12, rtol=0)
                assert len(result.branches) == 2
                for branch, angle in zip(result.branches, (pi / 4, -pi / 4), strict=True):
                    assert_allclose(branch.angle, angle, atol=1e-7, rtol=0)
                    assert_allclose(branch.energy, 2 * c + b0**2 - 2.0**-20, atol=1e-12, rtol=0)
                assert_allclose(result.drop, 2.0**-20, atol=1e-12, rtol=0)

    def test_first_downhill_branch_fails_accepted_energy_check(self):
        result = escape(self.h, self.b, self.seed, self.tangent)
        first = result.branches[0]
        assert first.angle > 0
        assert first.energy < result.seed_energy

        def check_accepted(energy):
            assert_allclose(energy, self.pins[1]["energy"], atol=1e-10, rtol=0, err_msg="wrong accepted energy")

        with assert_raises_regex(AssertionError, "wrong accepted energy"):
            check_accepted(first.energy)
        check_accepted(result.energy)

    def test_stable_direction(self):
        result = escape(self.h, self.b, self.seed, self.stable)
        assert_allclose(result.curvature, 4, atol=1e-6, rtol=0)
        assert not result.branches
        assert_array_equal(result.orbital, self.seed)

    def test_minimum_and_nonstationary_point(self):
        for angle in (self.pins[1]["angle"], 0.01):
            with self.subTest(angle=angle):
                u = np.array([cos(angle), sin(angle), 0])
                result = escape(self.h, self.b, u, [-sin(angle), cos(angle), 0])
                if angle == 0.01:
                    assert abs(result.slope) > 1e-7
                    assert result.curvature < -1e-6
                else:
                    assert result.curvature > 0
                assert not result.branches
                assert result.drop == 0
                assert_array_equal(result.orbital, u)

    def test_insufficient_decrease(self):
        result = escape(self.h, self.b, self.seed, self.tangent, min_drop=1.5)
        assert len(result.branches) == 2
        assert result.angle == 0
        assert result.drop == 0
        assert_array_equal(result.orbital, [1, 0, 0])
        assert_array_equal(self.seed, [1, 0, 0])

    def test_unbracketed_rotation(self):
        # With B = 0 the energy falls monotonically to the endpoint.
        with assert_raises_regex(RuntimeError, "no uphill bracket"):
            escape(self.h, np.zeros_like(self.h), self.seed, self.tangent)
        assert_array_equal(self.seed, [1, 0, 0])

    def test_failed_second_branch(self):
        def solve(objective, *, bounds, **kwargs):
            if bounds[0] < 0:
                return OptimizeResult(success=False)
            return minimize_scalar(objective, bounds=bounds, **kwargs)

        with patch("escape.minimize_scalar", solve), assert_raises_regex(RuntimeError, "relaxation failed"):
            escape(self.h, self.b, self.seed, self.tangent)
        assert_array_equal(self.seed, [1, 0, 0])

    def test_nonfinite_solution(self):
        fit = OptimizeResult(success=True, x=0.4, fun=np.nan)
        with patch("escape.minimize_scalar", return_value=fit), assert_raises_regex(RuntimeError, "relaxation failed"):
            escape(self.h, self.b, self.seed, self.tangent)
        assert_array_equal(self.seed, [1, 0, 0])

    def test_invalid_plane(self):
        for tangent in (self.seed, 2 * self.tangent):
            with self.subTest(tangent=tangent), assert_raises_regex(ValueError, "orthonormal"):
                escape(self.h, self.b, self.seed, tangent)
