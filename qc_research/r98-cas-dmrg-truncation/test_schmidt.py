"""Unit and regression checks for the central four-site cut."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from schmidt import RANKS, sector_hamiltonian, solve

# pin.py stdout, NumPy 2.6.0 and SciPy 1.18.1, open chain starting at J=1.
# ground_energy and truncations[*].{energy,discarded} at ranks 1, 4, 7, 16.
GROUND = -3.166703656283401
ENERGIES = [-3.1077815304165055, -3.1666903917529643, -3.166702911692342, GROUND]
DISCARDED = [0.03766689801407698, 6.098391767221606e-06, 2.0886823350324656e-07, 0.0]
ENERGY_TOL = 1e-11
PROB_TOL = 1e-12


class SchmidtTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = solve()

    def test_sector_hamiltonian(self):
        sector, h = sector_hamiltonian()
        np.testing.assert_array_equal(sector, [i for i in range(256) if i.bit_count() == 4])
        np.testing.assert_array_equal(h, h.T)
        # 11110000 has just one opposite bond, the central weak link.
        row = h[-1]
        np.testing.assert_equal(np.count_nonzero(row), 2)
        assert_allclose(row[-1], (4 + 0.7) / 4, rtol=0, atol=ENERGY_TOL)
        np.testing.assert_array_equal(row[sector == 0b11101000], [0.35])

    def test_ground_state(self):
        result = self.result
        assert_allclose(result.ground_energy, GROUND, rtol=0, atol=ENERGY_TOL)
        assert 0 <= result.residual <= ENERGY_TOL
        assert_allclose(np.linalg.norm(result.ground), 1, rtol=0, atol=PROB_TOL)
        weights = result.singular_values**2
        assert_allclose(weights.sum(), 1, rtol=0, atol=PROB_TOL)
        for k in RANKS[:-1]:
            assert weights[k - 1] - weights[k] > 1e-8

    def test_full_space_pins(self):
        np.testing.assert_equal(RANKS, (1, 4, 7, 16))
        result = self.result
        assert np.isfinite(result.energies).all()
        assert np.isfinite(result.discarded).all()
        assert_allclose(result.energies, ENERGIES, rtol=0, atol=ENERGY_TOL)
        assert_allclose(result.discarded, DISCARDED, rtol=0, atol=PROB_TOL)

    def test_normalized_projection(self):
        result = self.result
        np.testing.assert_equal(result.states.shape, (256, 4))
        assert_allclose(np.linalg.norm(result.states, axis=0), 1, rtol=0, atol=PROB_TOL)
        assert_allclose(result.leakage, 0, rtol=0, atol=PROB_TOL)
        ranks = np.linalg.matrix_rank(result.states.T.reshape(4, 16, 16), tol=PROB_TOL)
        np.testing.assert_array_equal(ranks, RANKS)
        fidelity = (result.ground @ result.states) ** 2
        assert_allclose(1 - fidelity, result.discarded, rtol=0, atol=PROB_TOL)

    def test_variational_recovery(self):
        result = self.result
        errors = result.energies - result.ground_energy
        assert np.all(errors >= -ENERGY_TOL)
        assert errors[0] > ENERGY_TOL
        assert_allclose(errors[-1], 0, rtol=0, atol=ENERGY_TOL)
        assert np.all(np.diff(result.discarded) < 0)
        np.testing.assert_equal(result.discarded[-1], 0)

    def test_reject_unsquared_tail(self):
        wrong = self.result.singular_values[1:].sum()
        np.testing.assert_array_less(PROB_TOL, abs(wrong - DISCARDED[0]))

    def test_reject_unnormalized_energy(self):
        sector, h = sector_hamiltonian()
        raw = self.result.states[sector, 0] * self.result.singular_values[0]
        wrong = raw @ h @ raw
        np.testing.assert_array_less(ENERGY_TOL, abs(wrong - ENERGIES[0]))
