"""Analytic limits and PySCF 2.15.1 pins from the (hkl, case) records of pin.py."""

import unittest

import numpy as np
from mag_form_factor import magnetic_scattering
from numpy.testing import assert_allclose, assert_array_less, assert_raises

POSITIONS = np.array([[0, 0, 0], [-1, 0, 1]])
MOMENTS = np.array([[1, 0, 2], [0, 1, -1]])
Q = np.pi / 2 * np.array([[0, 0, 1], [0, 0, -1], [1, 2, 2]])
ATOL = 1e-12


class MagneticScatteringTest(unittest.TestCase):
    def test_mixed_signed_amplitudes_and_spin_channels(self):
        transverse, intensity, channels = magnetic_scattering(Q, POSITIONS, MOMENTS)
        expected = [[1, -1j, 0], [1, 1j, 0], [4 / 9, -10 / 9 - 1j, 8 / 9 + 1j]]
        assert_allclose(transverse, expected, rtol=0, atol=ATOL)
        assert_allclose(intensity, [2, 2, 38 / 9], rtol=0, atol=ATOL)
        assert_allclose(channels[0], [[0, 0], [4, 0]], rtol=0, atol=ATOL)
        assert_allclose(channels[1], [[0, 4], [0, 0]], rtol=0, atol=ATOL)
        assert_allclose(channels[2], np.array([[145, 125], [269, 145]]) / 81, rtol=0, atol=ATOL)

    def test_conjugated_phase_fails_incident_plus_channel(self):
        # Inverting all positions conjugates the phases while keeping Q fixed.
        transverse, intensity, channels = magnetic_scattering(Q[:1], -POSITIONS, MOMENTS)
        assert_allclose(transverse[0], [1, 1j, 0], rtol=0, atol=ATOL)
        assert_allclose(intensity[0], 2, rtol=0, atol=ATOL)
        assert_allclose(channels[0, 1, 0], 0, rtol=0, atol=ATOL)
        with assert_raises(AssertionError):
            assert_allclose(channels[0], [[0, 0], [4, 0]], rtol=0, atol=ATOL)

    def test_transversality_and_spin_average(self):
        transverse, intensity, channels = magnetic_scattering(Q, POSITIONS, MOMENTS)
        direction = Q / np.linalg.norm(Q, axis=1, keepdims=True)
        assert_allclose((direction * transverse).sum(axis=1), 0, rtol=0, atol=ATOL)
        assert_allclose(intensity, [np.vdot(t, t) for t in transverse], rtol=0, atol=ATOL)
        assert_allclose(channels.sum(axis=(1, 2)) / 2, intensity, rtol=0, atol=ATOL)

    def test_longitudinal_oblique_null(self):
        q = Q[2]
        transverse, intensity, channels = magnetic_scattering([q], POSITIONS, [q, -2 * q])
        assert_allclose(transverse, 0, rtol=0, atol=ATOL)
        assert_array_less(intensity[0], 1e-24)
        assert_allclose(channels, 0, rtol=0, atol=ATOL)

    def test_equal_x_extinction_and_reinforcement(self):
        q = np.pi * np.array([[0, 0, 1], [0, 0, 2]])
        transverse, intensity, channels = magnetic_scattering(q, POSITIONS, [[1, 0, 0], [1, 0, 0]])
        assert_array_less(intensity[0], 1e-24)
        assert_allclose(intensity[1], 4, rtol=0, atol=ATOL)
        assert_allclose(transverse, [[0, 0, 0], [2, 0, 0]], rtol=0, atol=ATOL)
        assert_allclose(channels, [[[0, 0], [0, 0]], [[0, 4], [4, 0]]], rtol=0, atol=ATOL)

    def test_translation_changes_only_global_phase(self):
        shift = np.array([0.25, -0.5, 0.75])
        transverse, intensity, channels = magnetic_scattering(Q, POSITIONS, MOMENTS)
        moved, total, polarized = magnetic_scattering(Q, POSITIONS + shift, MOMENTS)
        assert_allclose(moved, np.exp(-1j * (Q @ shift))[:, None] * transverse, rtol=0, atol=ATOL)
        assert_allclose(total, intensity, rtol=0, atol=ATOL)
        assert_allclose(polarized, channels, rtol=0, atol=ATOL)

    def test_real_form_factors_weight_sites_before_squaring(self):
        for factors, expected in (
            (0.5, [[0.5, -0.5j, 0], [0.5, 0.5j, 0]]),
            ([1, 0.5], [[1, -0.5j, 0], [1, 0.5j, 0]]),
            ([[1, 0.5], [0.25, 0]], [[1, -0.5j, 0], [0.25, 0, 0]]),
        ):
            with self.subTest(factors=factors):
                transverse, _, _ = magnetic_scattering(Q[:2], POSITIONS, MOMENTS, factors)
                assert_allclose(transverse, expected, rtol=0, atol=ATOL)

    def test_reject_invalid_inputs(self):
        for args in (
            ([Q[0], [0, 0, 0]], POSITIONS, MOMENTS),
            ([[0, np.nan, 1]], POSITIONS, MOMENTS),
            (Q, POSITIONS * np.nan, MOMENTS),
            (Q, POSITIONS, [[1, 0, 0], [0, np.inf, 0]]),
            (Q, POSITIONS, MOMENTS, -np.inf),
            (Q, POSITIONS, MOMENTS + 1j),
            (Q[0], POSITIONS, MOMENTS),
            (Q, POSITIONS, MOMENTS[:1]),
            (Q, POSITIONS, MOMENTS, [1, 2, 3]),
        ):
            with self.subTest(args=args), assert_raises(ValueError):
                magnetic_scattering(*args)
