"""Check the multiplets and the low-temperature cluster response."""

import unittest

import linked_dimers
import numpy as np
import pin

TEMPERATURES = np.array([0.025, 0.05, 0.1, 0.2, 0.25])
RTOL = 1e-11


class LinkedDimersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        links = (0.0, 0.05, 0.1, np.uint8(0), np.float32(0.1))
        cls.references = [(k, pin.reference(float(k), TEMPERATURES)) for k in links]

    def test_multiplets_by_magnetization(self):
        for link, (sectors, _) in self.references:
            levels = linked_dimers.multiplets(link)
            np.testing.assert_equal(sum(2 * spin + 1 for spin, _ in levels), 16)
            for m, size in zip(range(-2, 3), (1, 4, 6, 4, 1), strict=True):
                with self.subTest(link=link, m=m):
                    energies = sorted(e for spin, e in levels if spin >= abs(m))
                    np.testing.assert_equal(len(energies), size)
                    np.testing.assert_equal(len(sectors[m]), size)
                    np.testing.assert_allclose(energies, sectors[m], rtol=0, atol=1e-12)

    def test_susceptibility_against_dense_trace(self):
        for link, (_, expected) in self.references:
            with self.subTest(link=link):
                chi = linked_dimers.susceptibility(link, TEMPERATURES)
                np.testing.assert_equal(chi.shape, TEMPERATURES.shape)
                np.testing.assert_array_less(0, chi)
                np.testing.assert_array_less(chi, np.inf)
                np.testing.assert_allclose(chi, expected, rtol=RTOL, atol=0)

    def test_susceptibility_of_independent_dimers(self):
        q = np.exp(-1 / TEMPERATURES)
        expected = 4 * q / (TEMPERATURES * (1 + 3 * q))
        chi = linked_dimers.susceptibility(0.0, TEMPERATURES)
        np.testing.assert_allclose(chi, expected, rtol=RTOL, atol=0)

    def test_low_temperature_link_regression(self):
        # NumPy 2.6.0 pin.py, K/J = 0.1, T/J = 0.05, J_chi[1].
        expected = 1.892162099717067e-7
        chi = linked_dimers.susceptibility(0.1, 0.05)
        np.testing.assert_allclose(chi, expected, rtol=RTOL, atol=0)
        omitted = linked_dimers.susceptibility(0.0, 0.05)
        np.testing.assert_array_less(0.1 * expected, abs(omitted - expected))
        with np.testing.assert_raises(AssertionError):
            np.testing.assert_allclose(omitted, expected, rtol=RTOL, atol=0)

    def test_susceptibility_rejects_invalid_temperature(self):
        for invalid in (0, -1, np.inf, -np.inf, np.nan):
            with self.subTest(temperature=invalid), np.testing.assert_raises(ValueError):
                linked_dimers.susceptibility(0.1, [0.05, invalid])

    def test_multiplets_reject_nonfinite_link(self):
        for invalid in (np.inf, -np.inf, np.nan):
            with self.subTest(link=invalid), np.testing.assert_raises(ValueError):
                linked_dimers.multiplets(invalid)
