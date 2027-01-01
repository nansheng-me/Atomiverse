"""Independent water regression and exact direct/exchange checks for MP2 scaling."""

import unittest
from contextlib import nullcontext
from fractions import Fraction
from itertools import product

import numpy as np
from scs import scaled_energy

# pin.py, PySCF 2.15.1, all-electron water RHF/STO-3G, conv_tol=1e-12.
# energies_Ha fields e_hf, e_corr_os, e_corr_ss, then the two energy pairs.
WATER_HF = -74.96302313846284
WATER_OS = -0.033515820085087335
WATER_SS = -0.00202983156183157
PLAIN = (-0.035545651646918905, -74.99856879010976)  # e_corr, e_tot
SCS = (-0.040895594622715324, -75.00391873308556)  # emp2_scs, e_tot_scs


def reference(direct, exchange, u, v):
    """Contract the exact model using direct and exchange terms, with HF = -10 Ha."""
    corr = (u + v) * direct - v * exchange
    return float(corr), float(-10 + corr)


class TestScaledEnergy(unittest.TestCase):
    def test_water(self):
        for scales, expected in (
            ({}, PLAIN),
            ({"os_scale": 1, "ss_scale": 1}, PLAIN),
            ({"os_scale": 6 / 5, "ss_scale": 1 / 3}, SCS),
            ({"ss_scale": 0}, (WATER_OS, WATER_HF + WATER_OS)),
            ({"os_scale": 0}, (WATER_SS, WATER_HF + WATER_SS)),
            ({"os_scale": 0, "ss_scale": 0}, (0, WATER_HF)),
        ):
            with self.subTest(scales=scales):
                actual = scaled_energy(WATER_HF, WATER_OS, WATER_SS, **scales)
                np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0, equal_nan=False)

    def test_independent_weights(self):
        # test_mp2_pack.cpp, RiMp2EnergyContractsActivePairsAndScalesSpinChannels.
        # For B = diag(1, 2), enumerate all ordered (i,a,j,b), including zeros.
        b_ia = ((1, 0), (0, 2))
        direct = exchange = Fraction(0)
        for i, a, j, b in product(range(2), repeat=4):
            g = b_ia[i][a] * b_ia[j][b]
            direct += Fraction(g * g, -4)
            exchange += Fraction(g * b_ia[i][b] * b_ia[j][a], -4)

        for u, v in (
            (1, 1),
            (1, 0),
            (0, 1),
            (0, 0),
            (Fraction(13, 10), 0),
            (Fraction(1, 4), Fraction(7, 4)),
            (1, Fraction(7, 4)),
            (Fraction(1, 4), 1),
            (-1, 2),
        ):
            with self.subTest(os_scale=u, ss_scale=v):
                actual = scaled_energy(-10, -6.25, -2, os_scale=float(u), ss_scale=float(v))
                expected = reference(direct, exchange, u, v)
                np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False)

    def test_one_occupied(self):
        # Retain only B[1,1] = 2. Both contractions give 2**4 / (-4).
        for v in (-2, 0, 1, 7):
            with self.subTest(ss_scale=v):
                actual = scaled_energy(-10, -4, 0, os_scale=1.3, ss_scale=v)
                expected = reference(-4, -4, Fraction(13, 10), v)
                np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False)

    def test_swapped_weights_negative_control(self):
        for u, v in ((1, 1), (Fraction(1, 4), Fraction(7, 4))):
            with self.subTest(os_scale=u, ss_scale=v):
                actual = scaled_energy(-10, -6.25, -2, os_scale=float(v), ss_scale=float(u))
                expected = reference(Fraction(25, -4), Fraction(17, -4), u, v)
                with nullcontext() if u == v else np.testing.assert_raises(AssertionError):
                    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False)

    def test_nonfinite_inputs(self):
        inputs = {"e_hf": -10, "e_corr_os": -6.25, "e_corr_ss": -2, "os_scale": 0, "ss_scale": 0}
        for key, value in product(inputs, (np.inf, -np.inf, np.nan)):
            with self.subTest(key=key, value=value), np.testing.assert_raises_regex(ValueError, "finite"):
                scaled_energy(**{**inputs, key: value})
