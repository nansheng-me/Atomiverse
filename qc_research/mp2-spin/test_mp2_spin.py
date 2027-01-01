"""Absolute energy checks for the two unscaled RHF-MP2 spin channels."""

import json
import unittest
from pathlib import Path

import numpy as np
from mp2_spin import spin_energies
from pin import WATER_OS_SS, determinant_energies


class TestSpinEnergies(unittest.TestCase):
    def test_water_spin_channels(self):
        water = json.loads(Path(__file__).with_name("water.json").read_text())
        eps = np.asarray(water["eps_Ha"])
        ovov = np.asarray(water["ovov_Ha"])
        reference = determinant_energies(eps, ovov)
        actual = spin_energies(eps, ovov)
        np.testing.assert_allclose(actual, reference, atol=1e-12, rtol=0, equal_nan=False)
        np.testing.assert_allclose(actual, water["os_ss_Ha"], atol=1e-12, rtol=0, equal_nan=False)
        np.testing.assert_allclose(actual, WATER_OS_SS, atol=1e-8, rtol=0, equal_nan=False)
        np.testing.assert_allclose(sum(actual), water["corr_Ha"], atol=1e-12, rtol=0, equal_nan=False)

        # A channel swap preserves the correlation energy but must fail the spin check.
        swapped = actual[::-1]
        np.testing.assert_allclose(sum(swapped), water["corr_Ha"], atol=1e-12, rtol=0, equal_nan=False)
        with np.testing.assert_raises(AssertionError):
            np.testing.assert_allclose(swapped, reference, atol=1e-12, rtol=0, equal_nan=False)

    def test_rank_one(self):
        # tests/cpu/scf/internal/test_mp2_pack.cpp. D = -4, sum G² = 25, sum (G-X)² = 16.
        eps = np.array([-1, -1, 1, 1])
        factors = np.diag([1, 2])
        ovov = np.multiply.outer(factors, factors)
        for method in (spin_energies, determinant_energies):
            with self.subTest(method=method.__name__):
                np.testing.assert_allclose(method(eps, ovov), (-6.25, -2), atol=1e-12, rtol=0, equal_nan=False)

    def test_one_occupied(self):
        # Only the alpha-beta pair can excite. G = 2 and D = -4.
        actual = spin_energies([-1, 1], [[[[2]]]])
        np.testing.assert_allclose(actual, (-1, 0), atol=1e-12, rtol=0, equal_nan=False)

    def test_determinant_narrow_inputs(self):
        # One alpha-beta pair gives G² / [2(e_i - e_a)]. The last G fits
        # exactly in float32, but its square does not.
        for eps, g, expected in (
            (np.array([-80, 1], dtype=np.int8), 0.125, -1 / 10368),
            (np.array([-1, 0.5], dtype=np.float32), 0.125, -1 / 192),
            (np.array([-1.0, 1.0]), 4097 / 32768, -((4097 / 32768) ** 2) / 4),
        ):
            with self.subTest(dtype=eps.dtype, g=g):
                ovov = np.full((1, 1, 1, 1), g, dtype=np.float32)
                actual = determinant_energies(eps, ovov)
                np.testing.assert_allclose(actual, (expected, 0), atol=1e-12, rtol=0, equal_nan=False)

    def test_determinant_energy_origin(self):
        eps = np.array([-0.500001, -0.5000008, -0.5, -0.5])
        factors = np.eye(2) / 64
        ovov = np.multiply.outer(factors, factors)
        # For gaps d_i = e_i - e_virtual, the two mixed pairs contribute
        # 2 G² / (d_1 + d_2) to each channel. Only OS also has diagonal pairs.
        d1, d2 = eps[:2] - eps[2]
        same = 2 / (64**4 * (d1 + d2))
        opposite = same + (1 / d1 + 1 / d2) / (2 * 64**4)
        for shift in (0.0, 0.5):
            with self.subTest(shift=shift):
                actual = determinant_energies(eps + shift, ovov)
                np.testing.assert_allclose(actual, (opposite, same), atol=1e-12, rtol=0, equal_nan=False)

    def test_rejects_invalid_inputs(self):
        eps = np.array([-1, 1])
        ovov = np.ones((1, 1, 1, 1))
        for energies, integrals in (
            (eps, ovov.ravel()),
            (eps, np.ones((1, 1, 1, 2))),
            (eps, np.empty((0, 2, 0, 2))),
            (eps[:1], ovov),
            ([0, 0], ovov),
            (eps[::-1], ovov),
            ([np.nan, 1], ovov),
            (eps, ovov * np.inf),
            (eps * 1j, ovov),
            (eps, ovov * 1j),
        ):
            with self.subTest(energies=energies, integrals=integrals), np.testing.assert_raises(ValueError):
                spin_energies(energies, integrals)
