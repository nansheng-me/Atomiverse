"""Check the zero-temperature XX ring spectrum in the spin basis."""

import json
import subprocess
import sys
import unittest
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

SITES, UP, EXCHANGE = 10, 4, 1.0
ATOL = 1e-12

# Single JSON record from python -B pin.py, Jordan-Wigner solution at L=10, N=4, J=1.
E0 = -3.077683537175253
GAP = 0.5877852522924728
ELASTIC = 0.1
EXPECTED = np.array(
    [
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.4, 0.4, 0.3, 0.2, 0.1],
        [
            0.0,
            0.058778525229247314,
            0.21266270208801,
            0.40287400534704065,
            0.5567581822058034,
            0.6155367074350506,
            0.5567581822058034,
            0.40287400534704065,
            0.21266270208800994,
            0.0587785252292473,
        ],
        [
            0.0,
            0.034549150281252626,
            0.22864745084375793,
            0.5640576474687263,
            0.8699593469062211,
            1.0,
            0.8699593469062211,
            0.5640576474687262,
            0.22864745084375784,
            0.03454915028125262,
        ],
    ]
)


def spin_spectrum():
    """Return sorted energies and weights indexed by eigenstate and momentum."""
    sites = range(SITES)
    basis = [sum(1 << j for j in state) for state in combinations(sites, UP)]
    index = {mask: i for i, mask in enumerate(basis)}
    h = np.zeros((len(basis), len(basis)))
    bonds = [(1 << j) | (1 << ((j + 1) % SITES)) for j in sites]
    for column, mask in enumerate(basis):
        for bond in bonds:
            if (mask & bond).bit_count() == 1:
                h[index[mask ^ bond], column] = -EXCHANGE / 2

    np.testing.assert_array_equal(h, h.T)
    energies, vectors = np.linalg.eigh(h)
    z = ((np.array(basis)[:, None] >> np.arange(SITES)) & 1) - 0.5
    amplitudes = vectors.T @ (vectors[:, :1] * z)
    weights = np.abs(np.fft.fft(amplitudes, axis=1, norm="ortho")) ** 2
    return energies, weights


def inelastic_moments(energies, weights):
    """Sum all excited lines, including every member of a degenerate level."""
    delta = energies[1:] - energies[0]
    return np.stack((np.ones_like(delta), delta, delta**2)) @ weights[1:]


class SpectralBalance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.energies, cls.weights = spin_spectrum()
        cls.moments = inelastic_moments(cls.energies, cls.weights)

    def assert_close(self, actual, expected):
        np.testing.assert_equal(np.shape(actual), np.shape(expected))
        np.testing.assert_equal(np.isfinite(actual), True)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL, equal_nan=False)

    def test_replay_particle_hole_pin(self):
        pin = Path(__file__).with_name("pin.py")
        record = json.loads(subprocess.check_output([sys.executable, "-B", str(pin)]))
        np.testing.assert_equal((record["L"], record["N"], record["J"]), (SITES, UP, EXCHANGE))
        np.testing.assert_equal(record["m"], list(range(SITES)))
        self.assert_close(record["E0"], E0)
        self.assert_close(record["gap"], GAP)
        self.assert_close(record["elastic"], ELASTIC)
        self.assert_close([record["M0"], record["M1"], record["M2"]], EXPECTED)

    def test_sector_and_elastic_row(self):
        dim = comb(SITES, UP)
        np.testing.assert_equal(self.energies.shape, (dim,))
        np.testing.assert_equal(self.weights.shape, (dim, SITES))
        np.testing.assert_equal(np.isfinite(self.energies), True)
        np.testing.assert_equal(np.isfinite(self.weights), True)
        np.testing.assert_equal(self.weights >= 0, True)
        self.assert_close(self.energies[0], E0)
        gap = self.energies[1] - self.energies[0]
        np.testing.assert_array_less(ATOL, gap)
        self.assert_close(gap, GAP)
        self.assert_close(self.weights[0, 0], ELASTIC)
        self.assert_close(self.weights[0, 1:], np.zeros(SITES - 1))

    def test_inelastic_moments(self):
        self.assert_close(self.moments, EXPECTED)
        self.assert_close(self.moments[:, 0], np.zeros(3))
        np.testing.assert_array_less(ATOL, self.moments[:, 1:])
        self.assert_close(self.moments, self.moments[:, -np.arange(SITES)])

    def test_sum_rules(self):
        self.assert_close(self.moments[0].sum(), UP * (SITES - UP) / SITES)
        q = 2 * np.pi * np.arange(SITES) / SITES
        self.assert_close(self.moments[1], -self.energies[0] * (1 - np.cos(q)) / SITES)

    def test_elastic_contamination_is_detected(self):
        full = self.weights.sum(axis=0)
        self.assert_close(full[0] - EXPECTED[0, 0], (UP - SITES / 2) ** 2 / SITES)
        self.assert_close(full[1:], EXPECTED[0, 1:])
        with np.testing.assert_raises(AssertionError):
            self.assert_close(full, EXPECTED[0])

    def test_swapped_spectra_are_detected_despite_equal_weight(self):
        swapped = self.weights.copy()
        swapped[:, [4, 5]] = swapped[:, [5, 4]]
        moments = inelastic_moments(self.energies, swapped)
        self.assert_close(moments[0], EXPECTED[0])
        self.assert_close(moments[0].sum(), EXPECTED[0].sum())
        with np.testing.assert_raises(AssertionError):
            self.assert_close(moments[1], EXPECTED[1])
