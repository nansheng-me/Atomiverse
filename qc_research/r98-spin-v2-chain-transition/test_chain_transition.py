"""Independent spectral regression and sum rules for the open six-site chain."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sector import solve


def check_close(actual, expected):
    """Compare finite values without scalar broadcasting or relative tolerance."""
    np.testing.assert_equal(np.shape(actual), np.shape(expected))
    np.testing.assert_equal(np.isfinite(actual).all(), True)
    np.testing.assert_equal(np.isfinite(expected).all(), True)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False)


def check_normalization(m0):
    check_close(m0.sum(), 6 / 4)


class ChainTransition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = Path(__file__).with_name("pin.py")
        cls.ref = json.loads(subprocess.check_output([sys.executable, "-B", str(pin)]))
        cls.spectrum = solve()

    def test_full_space_spectrum(self):
        s = self.spectrum
        np.testing.assert_equal(s.weights.shape, (20, 6))
        np.testing.assert_equal(s.gaps.shape, (20,))
        np.testing.assert_array_equal(s.q_indices, np.arange(6))
        np.testing.assert_array_equal(s.q_indices, self.ref["q_indices"])
        np.testing.assert_array_less(0, np.diff(s.gaps))
        check_close(s.gaps[0], 0.0)
        check_close(s.ground_energy, self.ref["ground_energy"])
        check_close(s.gaps, self.ref["gaps"])
        check_close(s.weights, self.ref["weights"])

    def test_fixed_open_chain_values(self):
        # pin.py stdout, NumPy 2.6.0, J=1, first excited multiplet at k=3.
        s = self.spectrum
        check_close(s.ground_energy, -2.493577133887926)
        check_close(s.gaps[1], 0.4915817769893933)
        check_close(s.weights[1, 3], 0.5456288321034233)
        check_close(s.m0[3], 0.7052153237226132)
        check_close(s.m1[3], 0.5541282519750955)

    def test_zeroth_moment(self):
        s = self.spectrum
        check_close(s.m0, self.ref["m0"])
        check_close(s.m0, self.ref["direct_m0"])
        check_close(s.weights.sum(axis=0), s.m0)

    def test_first_moment(self):
        s = self.spectrum
        check_close(s.m1, self.ref["m1"])
        check_close(s.m1, self.ref["direct_m1"])
        check_close(s.gaps @ s.weights, s.m1)

    def test_singlet_double_commutator(self):
        s = self.spectrum
        q = 2 * np.pi * s.q_indices / 6
        check_close(s.m1, -(1 - np.cos(q)) * 2 * s.ground_energy / (3 * 6))

    def test_total_weight(self):
        check_normalization(self.spectrum.m0)

    def test_missing_fourier_normalization_is_rejected(self):
        # Use the default forward transform, omitting the factor 1/sqrt(6).
        def unnormalized_fft(spins, *, norm):
            np.testing.assert_equal(norm, "ortho")
            return np.fft.fft(spins)

        with patch("sector.fft", new=unnormalized_fft):
            unnormalized = solve()
        check_close(unnormalized.m0.sum(), 9.0)
        with np.testing.assert_raises(AssertionError):
            check_normalization(unnormalized.m0)

    def test_uniform_probe(self):
        check_close(self.spectrum.weights[:, 0], np.zeros(20))

    def test_elastic_line(self):
        check_close(self.spectrum.weights[0], np.zeros(6))

    def test_opposite_wavevectors(self):
        s = self.spectrum
        check_close(s.weights, s.weights[:, -s.q_indices])
