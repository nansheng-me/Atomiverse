"""Pathwise CPU regression against analytic and independently rebuilt matrices."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import pin
from numpy.testing import assert_allclose, assert_array_equal, assert_raises, assert_raises_regex
from slater import Slater


class SlaterTest(unittest.TestCase):
    def setUp(self):
        self.walker = Slater()

    def check_state(self, x, reference):
        walker = self.walker
        assert walker.coordinates == tuple(x)
        a, b = walker.matrix, walker.inverse
        assert_array_equal(a, np.vander(x, increasing=True))
        stress = pin.TINY in x
        tol = 1e-6 if stress else 1e-11
        for det in (np.linalg.det(a), pin.vandermonde(x)):
            assert_allclose(walker.determinant, det, rtol=1e-12, atol=0 if stress else 1e-14)
        ref = np.asarray(reference)
        error = np.linalg.norm(b - ref, np.inf) / np.linalg.norm(ref, np.inf)
        assert error <= tol, (x, error, tol)
        for product in (a @ b, b @ a):
            residual = np.linalg.norm(product - np.eye(3), np.inf)
            assert residual <= tol, (x, residual, tol)

    def check_move(self, step, *, dense):
        walker = self.walker
        x = step["x"]
        assert walker.coordinates == x
        before = walker.matrix, walker.inverse, walker.determinant
        assert_allclose(before[2], step["det"], rtol=1e-12, atol=0 if pin.TINY in x else 1e-14)
        i, position = step["particle"], step["position"]
        move = walker.move(i, position, step["uniform"])
        assert isinstance(move.dense, bool)
        assert move.dense == dense
        assert json.loads(json.dumps(move)) == list(move)
        assert move.accepted == step["accepted"]
        assert move.accepted == (step["uniform"] < min(1, step["analytic_ratio"] ** 2))
        if step["analytic_ratio"] == 0:
            assert move.ratio == 0.0
            assert step["ratio"] == 0.0
            assert step["trial_inverse"] is None
        else:
            atol = 0 if position == pin.TINY or abs(step["analytic_ratio"]) <= 1e-8 else 1e-14
            for ratio in (step["ratio"], step["analytic_ratio"]):
                assert_allclose(move.ratio, ratio, rtol=1e-12, atol=atol)
            for det in (step["trial_det"], step["analytic_det"]):
                assert_allclose(move.ratio * before[2], det, rtol=1e-12, atol=atol)
        if move.accepted:
            trial = list(x)
            trial[i] = position
            self.check_state(trial, step["trial_inverse"])
        else:
            assert_array_equal(walker.matrix, before[0])
            assert_array_equal(walker.inverse, before[1])
            assert walker.determinant == before[2]
            self.check_state(x, np.linalg.solve(np.vander(x, increasing=True), np.eye(3)))

    def test_seeded_replay(self):
        steps = list(pin.replay())
        assert len(steps) == 64
        assert sum(t["accepted"] for t in steps) == 61
        self.check_state(pin.START, np.linalg.solve(np.vander(pin.START, increasing=True), np.eye(3)))
        for k, step in enumerate(steps):
            with self.subTest(step=k):
                self.check_move(step, dense=False)
        assert self.walker.coordinates == (-2.625, -0.25, 1.0)
        assert_allclose(self.walker.determinant, 10.76171875, rtol=1e-12, atol=1e-14)

    def test_sign_change_and_strict_acceptance(self):
        for uniform in (1 / 32, 1 / 64, 1 / 128):
            self.check_move(pin.proposal(pin.START, 0, 0.5, uniform), dense=False)
        assert self.walker.determinant == -0.25

    def test_grid_threshold_after_updates(self):
        for i in range(3):
            x = self.walker.coordinates
            self.check_move(pin.proposal(x, i, x[i] + 0.125, 0.0), dense=False)
        threshold = (105 / 128) ** 2
        for uniform in (threshold, np.nextafter(threshold, 0.0)):
            step = pin.proposal(self.walker.coordinates, 0, -0.75, uniform)
            assert step["accepted"] == (uniform < threshold)
            self.check_move(step, dense=False)

    def test_near_node_at_negative_one(self):
        t = pin.TINY
        step = pin.proposal(pin.START, 2, -1 + t, 2.0**-58 * (1 - t))
        assert not step["accepted"]
        expected = (-1 + t) * t / 2
        assert_allclose(step["ratio"], expected, rtol=1e-12, atol=0)
        with patch("slater.lu_solve", side_effect=AssertionError("solve on rejection")):
            self.check_move(step, dense=True)

    def test_negative_ratio_at_grid_threshold(self):
        for i, position in enumerate((-4.0, -2.625, 3.625)):
            self.check_move(pin.proposal(self.walker.coordinates, i, position, 0.0), dense=False)
        # The rounded product r*r can be one ulp above the reference r**2.
        step = pin.proposal(self.walker.coordinates, 0, -0.875, (504 / 671) ** 2)
        assert not step["accepted"]
        self.check_move(step, dense=False)

    def test_recovery_after_near_node_update(self):
        self.check_move(pin.proposal(pin.START, 0, 2.0**-23, 0.0), dense=False)
        self.check_move(pin.proposal(self.walker.coordinates, 0, -0.875, 0.0), dense=True)

    def test_clustered_grid_recovery(self):
        steps = list(pin.clustered_replay())
        assert len(steps) == 88
        roundoff = 0.0
        for k, step in enumerate(steps, 1):
            with self.subTest(step=k):
                assert step["accepted"]
                dense = roundoff > 1e-12
                self.check_move(step, dense=dense)
                if dense:
                    roundoff = 0.0
                trial = list(step["x"])
                trial[step["particle"]] = step["position"]
                condition = np.linalg.cond(np.vander(trial, increasing=True), np.inf)
                roundoff += len(trial) * np.finfo(float).eps * condition
        assert self.walker.coordinates == (-3.75, -3.5, -3.25)

    def test_round_trips_limit_accumulated_error(self):
        reference = np.linalg.solve(np.vander(pin.START, increasing=True), np.eye(3))
        for _ in range(40):
            for shift in [-0.125] * 5 + [0.125] * 5:
                for i in range(3):
                    move = self.walker.move(i, self.walker.coordinates[i] + shift, 0.0)
                    assert move.accepted
            self.check_state(pin.START, reference)

    def test_wrong_inverse_orientation_fails(self):
        row = np.array([1.0, 0.5, 0.25])
        wrong = row @ self.walker.inverse[0, :]
        expected = pin.proposal(pin.START, 0, 0.5, 0.0)["ratio"]
        assert wrong == 0.5
        assert expected == -0.125
        with assert_raises(AssertionError):
            assert_allclose(wrong, expected, rtol=1e-12, atol=1e-14)

    def test_node_and_tiny_rejection_do_not_solve(self):
        with patch("slater.lu_solve", side_effect=AssertionError("solve on rejection")):
            self.check_move(pin.proposal(pin.START, 0, 0.0, 0.0), dense=False)
            self.check_move(pin.proposal(pin.START, 0, pin.TINY, 0.5), dense=True)
        self.check_move(pin.proposal(pin.START, 0, -1.125, 0.5), dense=False)

    def test_tiny_acceptance_and_recovery(self):
        self.check_move(pin.proposal(pin.START, 0, pin.TINY, 0.0), dense=True)
        self.check_move(pin.proposal((pin.TINY, 0.0, 1.0), 2, 0.5, 0.5), dense=True)
        self.check_move(pin.proposal((pin.TINY, 0.0, 1.0), 0, -1.0, 0.5), dense=True)
        self.check_move(pin.proposal(pin.START, 1, 0.125, 0.5), dense=False)

    def test_box_rejection_keeps_state(self):
        self.check_move(pin.proposal(pin.START, 2, 4.0, 0.0), dense=False)
        before = self.walker.matrix, self.walker.inverse, self.walker.determinant
        move = self.walker.move(2, 4.125, 0.0)
        assert not move.accepted
        assert move.ratio is None
        assert_array_equal(self.walker.matrix, before[0])
        assert_array_equal(self.walker.inverse, before[1])
        assert self.walker.determinant == before[2]
        self.check_move(pin.proposal((-1.0, 0.0, 4.0), 2, 3.875, 0.0), dense=False)

    def test_nonfinite_ratio_recovers_from_coordinates(self):
        # Inject a fault into the cached inverse only.
        self.walker._b[0, 0] = np.nan
        self.check_move(pin.proposal(pin.START, 0, 0.5, 0.0), dense=True)

    def test_reject_above_threshold_after_clustered_updates(self):
        for i, position in [(2, 0.125), (2, 3.0), (0, 3.125)]:
            self.check_move(pin.proposal(self.walker.coordinates, i, position, 0.0), dense=False)
        step = pin.proposal(self.walker.coordinates, 1, 4.0, 0.008711111111112)
        assert step["ratio"] == 7 / 75
        assert not step["accepted"]
        self.check_move(step, dense=False)

    def test_rebuild_on_current_grid_move(self):
        for i, position in [(2, -3.75), (0, -3.5), (1, -3.625)]:
            self.check_move(pin.proposal(self.walker.coordinates, i, position, 0.0), dense=i == 1)

    def test_singular_rounded_matrix_preserves_walker(self):
        walker = self.walker
        assert walker.move(1, 1 - pin.TINY, 0.0).accepted
        before = walker.matrix, walker.inverse, walker.determinant
        # Despite distinct coordinates, the rounded square column is 2*x - 1.
        trial = np.vander([1 + pin.TINY, 1 - pin.TINY, 1.0], increasing=True)
        assert_array_equal(trial[:, 2], 2 * trial[:, 1] - 1)
        with assert_raises_regex(np.linalg.LinAlgError, "singular"):
            walker.move(0, 1 + pin.TINY, 0.0)
        assert_array_equal(walker.matrix, before[0])
        assert_array_equal(walker.inverse, before[1])
        assert walker.determinant == before[2]

    def test_invalid_dense_result_preserves_walker(self):
        for value in (np.nan, 0.0):
            with self.subTest(value=value), patch("slater.lu_solve", return_value=np.full((3, 3), value)):
                with assert_raises_regex(np.linalg.LinAlgError, "Unstable"):
                    self.walker.move(0, pin.TINY, 0.0)
                self.check_state(pin.START, np.linalg.solve(self.walker.matrix, np.eye(3)))
