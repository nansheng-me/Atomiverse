"""Analytic dimers, independent full-space pins, and leg-exchange symmetry."""

import unittest

import numpy as np
from ladder import Ladder, Sector, _exchange
from pin import references

# pin.py with NumPy 2.6.0, J_rung=1. Columns are J_leg, E0, E1, gap.
COUPLED = {
    1: [],
    2: [
        (0.05, -1.5009610647971563, -0.525, 0.9759610647971563),
        (0.10, -1.5039392014169455, -0.55, 0.9539392014169454),
    ],
    3: [
        (0.05, -2.251921798288317, -1.2859945326272233, 0.9659272656610938),
        (0.10, -2.2578724361443108, -1.3233256225582335, 0.9345468135860773),
    ],
    4: [
        (0.05, -3.002882531999317, -2.041960472145314, 0.9609220598540031),
        (0.10, -3.011805687661766, -2.0870745800653974, 0.9247311075963687),
    ],
}


class LadderTest(unittest.TestCase):
    def test_spectrum_against_dimers_and_full_space(self):
        for rungs in range(1, 5):
            ladder = Ladder(rungs)
            # S1.S2 = (S_total^2 - 3/2)/2, with one triplet costing one unit.
            ground = -0.75 * rungs
            pins = [(0.0, ground, ground + 1, 1.0), *COUPLED[rungs]]
            dense = references(rungs, [row[0] for row in pins])
            for (coupling, e0, e1, gap), ref in zip(pins, dense, strict=True):
                with self.subTest(rungs=rungs, coupling=coupling):
                    result = ladder.solve(coupling)
                    levels = (result.ground, result.triplet)
                    energies = [level.energy for level in levels] + [result.gap]
                    full = [ref["E0"], ref["E1"], ref["gap"]]
                    tol = 1e-12 if coupling == 0 else 1e-10
                    for actual, expected in (
                        (energies, [e0, e1, gap]),
                        (full, [e0, e1, gap]),
                        (energies, full),
                    ):
                        np.testing.assert_array_equal(np.isfinite(actual), True)
                        np.testing.assert_allclose(actual, expected, atol=tol, rtol=0)

                    copies = rungs if coupling == 0 else 1
                    np.testing.assert_equal(ref["multiplicities"], [1, 3 * copies])
                    sign = (-1) ** rungs
                    np.testing.assert_equal(ref["parities"], [sign, -sign])
                    for level, parity in zip(levels, ref["parities"], strict=True):
                        np.testing.assert_allclose(level.parity, parity, atol=1e-10, rtol=0)
                        for norm in (level.residual, level.parity_residual):
                            np.testing.assert_equal(np.isfinite(norm), True)
                            np.testing.assert_allclose(norm, 0, atol=1e-10, rtol=0)

    def test_two_rungs_near_decoupling(self):
        ladder = Ladder(2)
        for j in (1e-8, 1e-12, -1e-12, -1e-8, -1e-6, -1e-5, -1e-4):
            with self.subTest(j=j):
                ref = next(references(2, [j]))
                # Two-rung singlet eigenvalue and lower one-triplet hopping mode.
                e0 = -(1 + j) / 2 - np.sqrt(1 - j + j**2)
                e1 = -(1 + abs(j)) / 2
                np.testing.assert_equal(ref["multiplicities"], [1, 3])
                np.testing.assert_equal(ref["parities"], [1, -1])
                np.testing.assert_allclose(
                    [ref["E0"], ref["E1"], ref["gap"], ladder.solve(j).gap],
                    [e0, e1, e1 - e0, e1 - e0],
                    atol=1e-14,
                    rtol=0,
                )

    @staticmethod
    def assert_commutes(h, swap):
        commutator = h[:, swap] - h[swap, :]
        np.testing.assert_allclose(
            abs(commutator).max(), 0, atol=1e-12, rtol=0, err_msg="H fails global leg-swap symmetry"
        )

    def test_global_swap_involution_and_commutator(self):
        for rungs in range(1, 5):
            for m in (0, 1):
                sector = Sector(rungs, m)
                swap = sector.swap
                np.testing.assert_array_equal(swap[swap], np.arange(swap.size))
                for coupling in (0.0, 0.05, 0.10):
                    with self.subTest(rungs=rungs, m=m, coupling=coupling):
                        h = sector.hamiltonian(coupling)
                        np.testing.assert_equal((h - h.T).nnz, 0)
                        self.assert_commutes(h, swap)

    def test_missing_leg_breaks_swap_symmetry(self):
        sector = Sector(3, 0)
        intact = sector.hamiltonian(0.10)
        self.assert_commutes(intact, sector.swap)
        states = np.array([s for s in range(64) if s.bit_count() == 3])
        missing_leg = _exchange(states, [(1, 3), (3, 5)])
        faulty = intact - 0.10 * missing_leg
        with np.testing.assert_raises_regex(AssertionError, "H fails global leg-swap symmetry"):
            self.assert_commutes(faulty, sector.swap)
