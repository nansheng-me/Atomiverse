"""Finite-chain unit checks and the full-spectrum gauge regression."""

import unittest
from math import atan2, cos, sin, tau

import numpy as np
import pin
from chain import gauge, hamiltonian
from numpy.testing import assert_allclose, assert_array_less, assert_equal, assert_raises


def assert_spectrum(h, expected):
    assert_allclose(np.linalg.eigvalsh(h), expected, atol=1e-12, rtol=0)


class SpinChainTests(unittest.TestCase):
    def test_narrow_integer_length(self):
        length = np.int8(7)
        args = (0.8, 0.7, 0.6, True)
        h = hamiltonian(length, *args)
        u = gauge(length, 0.8, 0.6)
        assert_equal(h.shape, (128, 128))
        assert_equal(u.shape, (128,))
        assert_equal(h, hamiltonian(7, *args))
        assert_equal(u, gauge(7, 0.8, 0.6))
        assert_equal(pin.reference(length, *args)[0], pin.reference(7, *args)[0])

    def test_unsigned_longitudinal_exchange(self):
        args = (2, 0, np.uint8(1), 0, False)
        expected = [0.25, -0.25, -0.25, 0.25]
        assert_equal(hamiltonian(*args).diagonal(), expected)
        assert_equal(pin.reference(*args)[0].diagonal(), expected)

    def test_unsigned_dm_exchange(self):
        # Open three-site hopping with amplitude 1/2 gives E_min = -cos(pi/4).
        args = (3, 0, 0, np.uint8(1), False)
        ground = -1 / np.sqrt(2)
        assert_allclose(np.linalg.eigvalsh(hamiltonian(*args))[0], ground, atol=1e-12, rtol=0)
        assert_allclose(pin.reference(*args)[1][0], ground, atol=1e-12, rtol=0)

    def test_open_dimer(self):
        # Jz/4 twice and -Jz/4 ± hypot(J,D)/2 at Jz=0.7 and R=1.
        h = hamiltonian(2, 0.8, 0.7, 0.6, False)
        assert_spectrum(h, [-0.675, 0.175, 0.175, 0.325])

    def test_cartesian_rotation_and_complete_spectrum(self):
        for args in pin.cases():
            with self.subTest(case=args):
                length, j, _, d, ring = args
                reference, levels, residuals = pin.reference(*args)
                if ring:
                    assert_array_less(residuals["plane_wave"], 1e-12)
                h = hamiltonian(*args)
                u = gauge(length, j, d)
                assert_allclose(h, h.conj().T, atol=1e-13, rtol=0)
                assert_allclose(h, u[:, None] * reference * u.conj(), atol=1e-13, rtol=0)
                assert_equal(levels.shape, (2**length,))
                assert_spectrum(h, levels)

    def test_open_chain_depends_only_on_exchange_magnitude(self):
        for length in (4, 5):
            expected = np.linalg.eigvalsh(hamiltonian(length, 1.0, 0.7, 0.0, False))
            for d in (-0.6, 0.6):
                with self.subTest(length=length, d=d):
                    assert_spectrum(hamiltonian(length, 0.8, 0.7, d, False), expected)

    def test_ring_flux_period(self):
        for length in (4, 5):
            with self.subTest(length=length):
                phi = atan2(0.6, 0.8) + tau / length
                original = hamiltonian(length, 0.8, 0.7, 0.6, True)
                shifted = hamiltonian(length, cos(phi), 0.7, sin(phi), True)
                assert_allclose(shifted, original, atol=1e-13, rtol=0)
                assert_spectrum(shifted, np.linalg.eigvalsh(original))

    def test_omitting_ring_twist_fails_spectral_check(self):
        for length in (4, 5):
            with self.subTest(length=length):
                _, levels, _ = pin.reference(length, 0.8, 0.7, 0.6, True)
                # Same R and Jz, with the closing phase set to one.
                untwisted = hamiltonian(length, 1.0, 0.7, 0.0, True)
                with assert_raises(AssertionError):
                    assert_spectrum(untwisted, levels)
                error = np.max(np.abs(np.linalg.eigvalsh(untwisted) - levels))
                assert_array_less(0.1, error)

    def test_single_site_rejected(self):
        with assert_raises(ValueError):
            hamiltonian(1, 0.8, 0.7, 0.6, True)
        with assert_raises(ValueError):
            pin.reference(1, 0.8, 0.7, 0.6, True)
