"""CPU checks against the independent PySCF pin, including the wrong-sector regression."""

import unittest

import numpy as np
from pin import ATOL, PROJECTOR_ATOL, reference
from sector import OppositeSpin, solve


class SectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pin = reference()
        cls.model = OppositeSpin(cls.pin["h_ha"], cls.pin["eri_ha"])
        cls.matrix = np.array(cls.pin["matrix_ha"])
        cls.diagonal = cls.model.diagonal()
        cls.even = np.array(cls.pin["parity"]) == 1
        cls.odd = np.array(cls.pin["odd_seed"])

    def check_even_root(self, pair):
        x = pair.vector
        assert pair.stop == "residual"
        assert abs(np.linalg.norm(x) - 1) <= ATOL
        assert pair.residual <= ATOL
        assert np.linalg.norm(self.matrix @ x - pair.energy * x) <= ATOL
        assert np.linalg.norm(x[~self.even]) <= ATOL, "forbidden odd component"
        assert abs(pair.energy - self.pin["energy_ha"]) <= ATOL, "wrong even root"
        assert np.linalg.norm(np.outer(x, x) - self.pin["projector"]) <= PROJECTOR_ATOL

    def test_action_and_diagonal_against_all_columns(self):
        columns = np.column_stack([self.model.apply(unit) for unit in np.eye(4)])
        assert np.linalg.norm(columns - self.matrix) <= ATOL
        assert np.linalg.norm(self.diagonal - self.matrix.diagonal()) <= ATOL
        symmetry = np.diag(self.pin["parity"])
        assert np.linalg.norm(columns - columns.T) <= ATOL
        assert np.linalg.norm(columns @ symmetry - symmetry @ columns) <= ATOL

    def test_projected_restart_and_action_limit(self):
        calls = []

        def counted(vector):
            assert len(calls) < 2, "third Hamiltonian action"
            calls.append(vector.copy())
            return self.model.apply(vector)

        pair = solve(counted, self.diagonal, self.even, self.odd, budget=2)
        assert pair.reseeded
        assert pair.actions == len(calls) == 2
        np.testing.assert_array_equal(calls[0], [1, 0, 0, 0])
        assert np.linalg.norm(np.array(calls)[:, ~self.even]) <= ATOL
        self.check_even_root(pair)

    def test_in_place_action_preserves_basis(self):
        diagonal = np.array([-1.0, -0.25, -0.25, 0.5])
        for action in (lambda x: diagonal * x, lambda x: np.multiply(diagonal, x, out=x)):
            pair = solve(action, diagonal, self.even, self.odd, budget=2)
            assert pair.stop == "residual"
            assert pair.actions == 1
            assert pair.residual == 0
            assert np.linalg.norm(diagonal * pair.vector - pair.energy * pair.vector) == 0
            assert pair.energy == -1.0
            np.testing.assert_array_equal(np.abs(pair.vector), [1, 0, 0, 0])

    def test_one_action_exhausts_budget(self):
        calls = 0

        def counted(vector):
            nonlocal calls
            calls += 1
            assert calls == 1
            return self.model.apply(vector)

        pair = solve(counted, self.diagonal, self.even, self.odd, budget=1)
        assert pair.stop == "budget"
        assert pair.actions == calls == 1
        assert abs(pair.residual - abs(self.matrix[3, 0])) <= ATOL
        assert pair.residual > ATOL

    def test_mixed_seed_preserves_even_projection(self):
        seed = np.add(self.odd, [1, 0, 0, 2])
        pair = solve(self.model.apply, self.diagonal, self.even, seed, budget=2)
        assert not pair.reseeded
        assert pair.actions == 2
        self.check_even_root(pair)

    def test_identity_projector_accepts_exact_wrong_sector(self):
        identity = np.ones_like(self.even)
        wrong = solve(self.model.apply, self.diagonal, identity, self.odd, budget=2)
        assert wrong.actions == 1
        assert not wrong.reseeded
        assert wrong.residual <= ATOL
        assert np.linalg.norm(wrong.vector[~self.even]) >= 1 - ATOL
        assert abs(wrong.energy - self.pin["odd_energy_ha"]) <= ATOL
        assert abs(wrong.energy - self.pin["energy_ha"]) > 1e-2
        with np.testing.assert_raises_regex(AssertionError, "forbidden odd component"):
            self.check_even_root(wrong)

    def test_exact_upper_even_seed_fails_rank_check(self):
        # From the even block, (E_upper - A) / K = 3 + sqrt(10).
        upper = [1, 0, 0, 3 + np.sqrt(10)]
        pair = solve(self.model.apply, self.diagonal, self.even, upper, budget=2)
        with np.testing.assert_raises_regex(AssertionError, "wrong even root"):
            self.check_even_root(pair)

    def test_full_residual_survives_projection_of_dependent_correction(self):
        # A symmetry-breaking coupling leaves only a forbidden residual.
        broken = self.matrix.copy()
        broken[0, 3] = broken[3, 0] = 0
        broken[0, 1] = broken[1, 0] = 0.25
        pair = solve(broken.__matmul__, self.diagonal, self.even, self.odd, budget=2)
        assert pair.stop == "dependent"
        assert pair.actions == 1
        assert abs(pair.residual - 0.25) <= ATOL

    def test_invalid_inputs_do_not_spend_actions(self):
        for seed in (np.zeros(4), [1, 0], [np.inf, 1, 0, 0], [0, np.nan, 1, 0], [1j, 0, 0, 0]):
            with np.testing.assert_raises(ValueError):
                solve(self.fail, self.diagonal, self.even, seed, budget=2)
        for budget in (0, -1, 1.5, True):
            with np.testing.assert_raises(ValueError):
                solve(self.fail, self.diagonal, self.even, self.odd, budget)
        with np.testing.assert_raises_regex(ValueError, "nonempty"):
            solve(self.fail, self.diagonal, np.zeros_like(self.even), self.odd, budget=2)

    def test_nonfinite_image_rejected(self):
        with np.testing.assert_raises(ValueError):
            solve(lambda x: x * np.nan, self.diagonal, self.even, self.odd, budget=2)
