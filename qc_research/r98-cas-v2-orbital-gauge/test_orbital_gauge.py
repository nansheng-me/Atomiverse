"""Regression checks for the fixed-population Hubbard orbital gauges."""

import unittest
from math import sqrt

from numpy.testing import assert_allclose
from pin import DIMER, FOUR_SITES, check_chain, site_solution


class SiteSolution(unittest.TestCase):
    def test_dimer_hamiltonian(self):
        # In order (0,0), (0,1), (1,0), (1,1), only double occupations cost U.
        expected = [[3, -1, -1, 0], [-1, 0, 0, -1], [-1, 0, 0, -1], [0, -1, -1, 3]]
        assert_allclose(site_solution(DIMER).hamiltonian, expected, atol=1e-11, rtol=0)

    def test_fractional_hopping(self):
        # Lower singlet eigenvalue for U = 3 and t = 1/2.
        for epsilon in ((0, 0), (0.0, 0.0)):
            state = site_solution(DIMER._replace(epsilon=epsilon, hopping=(0.5,)))
            assert state.hamiltonian[0, 1] == -0.5
            assert_allclose(state.energy, (3 - sqrt(13)) / 2, atol=1e-11, rtol=0)


class OrbitalGauge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dimer = check_chain(DIMER)
        cls.chain = check_chain(FOUR_SITES)

    def test_analytic_dimer(self):
        # Lower singlet eigenvalue, U dE/dU, and gap to the triplet at zero.
        for basis in ("site", "identity", "rotated"):
            state = self.dimer[basis]
            assert_allclose([state["energy_ha"], state["w_ha"], state["gap_ha"]], [-1, 0.6, 1], atol=1e-11, rtol=0)

    def test_four_site_reference(self):
        # PySCF 2.15.1, pin.py cases[1].identity, full 36-determinant space.
        expected = [-1.93868624729614, 0.941297001011317, 0.676149973265602]
        for basis in ("site", "identity", "rotated"):
            state = self.chain[basis]
            assert_allclose([state["energy_ha"], state["w_ha"], state["gap_ha"]], expected, atol=1e-11, rtol=0)

    def test_isolated_singlet(self):
        for case in (self.dimer, self.chain):
            for gauge in ("identity", "rotated"):
                state = case[gauge]
                assert state["gap_ha"] > 1e-6
                assert_allclose(state["spin_squared"], 0, atol=1e-11, rtol=0)

    def test_inverse_determinant_lift(self):
        for case in (self.dimer, self.chain):
            for gauge in ("identity", "rotated"):
                state = case[gauge]
                assert_allclose(state["overlap"], 1, atol=1e-11, rtol=0)
                assert_allclose(state["residual_ha"], 0, atol=1e-11, rtol=0)
                assert_allclose(state["lifted_w_ha"], state["w_ha"], atol=1e-11, rtol=0)

    def test_density_contractions(self):
        for case in (self.dimer, self.chain):
            for gauge in ("identity", "rotated"):
                state = case[gauge]
                assert_allclose([state["trace"], state["contraction_error"]], [case["sites"], 0], atol=1e-11, rtol=0)
                assert_allclose(state["rdm_energy_ha"], state["energy_ha"], atol=1e-11, rtol=0)

    def test_gauge_invariance(self):
        for case in (self.dimer, self.chain):
            for key in ("energy_ha", "w_ha", "rdm_energy_ha", "lifted_w_ha"):
                assert_allclose(case["rotated"][key], case["identity"][key], atol=1e-11, rtol=0)

    def test_mismatched_interaction(self):
        # PySCF 2.15.1, pin.py cases[].rotated.wrong_g_error_ha, sensitive to the ordered angles.
        for case, expected in ((self.dimer, 1.0911940506428284), (self.chain, 0.6936331871429806)):
            assert_allclose(case["identity"]["wrong_g_error_ha"], 0, atol=1e-11, rtol=0)
            error = case["rotated"]["wrong_g_error_ha"]
            assert error > 1e-3
            assert_allclose(error, expected, atol=1e-11, rtol=0)
