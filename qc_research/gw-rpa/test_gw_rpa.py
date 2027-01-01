"""CPU checks against the offline finite-q pin and independent transition sum."""

import json
import unittest
from pathlib import Path

import numpy as np
from pin import ATOL, explicit_sum
from polarizability import polarizability


def check_matrix(actual, expected):
    np.testing.assert_equal(actual.shape, (4, 3, 3))
    np.testing.assert_equal(expected.shape, actual.shape)
    np.testing.assert_equal(np.isfinite(actual).all(), True)
    np.testing.assert_equal(np.isfinite(expected).all(), True)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL, equal_nan=False)


class TestPolarizability(unittest.TestCase):
    def setUp(self):
        pin = json.loads(Path(__file__).with_name("reference.json").read_text())
        self.energies = np.array(pin["energies_Ha"])
        self.nocc = pin["nocc"]
        self.shift = pin["shift"]
        self.destinations = pin["destinations"]
        self.amplitudes = np.array(pin["amplitudes_real"]) + 1j * np.array(pin["amplitudes_imag"])
        self.frequencies = np.array(pin["frequencies_Ha"])
        self.expected = np.array(pin["chi0_real_per_Ha"]) + 1j * np.array(pin["chi0_imag_per_Ha"])

    def test_explicit_poles_match_pin(self):
        scalar = explicit_sum(self.energies, self.destinations, self.amplitudes, self.frequencies)
        check_matrix(scalar, self.expected)

    def test_finite_q_response(self):
        actual = polarizability(self.energies, self.nocc, self.shift, self.amplitudes, self.frequencies)
        check_matrix(actual, self.expected)
        check_matrix(actual, actual.conj().swapaxes(-1, -2))
        np.testing.assert_array_less(1e-6, np.abs(actual[:, 0, 1].imag))
        np.testing.assert_equal(np.linalg.eigvalsh(actual).max() <= ATOL, True)

    def test_zero_shift_fails_finite_q_comparison(self):
        control = polarizability(self.energies, self.nocc, 0, self.amplitudes, self.frequencies)
        with np.testing.assert_raises(AssertionError):
            check_matrix(control, self.expected)
        np.testing.assert_array_less(1e-6, np.max(np.abs(control - self.expected)))

    def test_negative_shift_wraps_on_rectangular_band_block(self):
        # For k=1 only the second virtual at k=0 contributes, with gap 5 Ha.
        energies = [[-1, 1, 4], [-1, 1, 2], [-1, 1, 2]]
        amplitudes = np.zeros((3, 1, 1, 2), dtype=complex)
        amplitudes[1, 0, 0, 1] = 1j
        actual = polarizability(energies, 1, -4, amplitudes, [0, 5])
        np.testing.assert_allclose(actual[:, 0, 0], [-4 / 15, -2 / 15], atol=ATOL, rtol=0, equal_nan=False)

    def test_zero_gap_at_wrapped_pair(self):
        self.energies[0, self.nocc] = self.energies[2, self.nocc - 1]
        with np.testing.assert_raises_regex(ValueError, "positive"):
            polarizability(self.energies, self.nocc, self.shift, self.amplitudes, self.frequencies)

    def test_invalid_inputs(self):
        args = [self.energies, self.nocc, self.shift, self.amplitudes, self.frequencies]
        for index, value in (
            (0, self.energies[0]),
            (0, self.energies + 1j),
            (0, np.full_like(self.energies, np.nan)),
            (1, 0),
            (1, True),
            (2, 1.5),
            (3, self.amplitudes[:, :, :, :1]),
            (3, np.full_like(self.amplitudes, np.inf)),
            (4, []),
            (4, [1j]),
            (4, [np.nan]),
        ):
            with self.subTest(index=index, value=value), np.testing.assert_raises(ValueError):
                polarizability(*args[:index], value, *args[index + 1 :])
