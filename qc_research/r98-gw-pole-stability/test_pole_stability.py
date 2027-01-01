"""Recover clustered diagonal GW self-energy moments from off-pole samples."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from fixtures.gw.gw import correlation, modes, poles

CENTERS = np.array([-2.0, 2.0])
RADIUS = 1 / 8
SAMPLES = (CENTERS[:, None] + RADIUS * np.array([-2, -1, 1, 2])).ravel()
HELD_OUT = np.array([-2.375, -1.8125, 0.0, 1.625, 2.1875])
ATOL = 2e-14

# Offline pin.py (Python 3.12 Fraction), rounded once to binary64.
# Each pair of clusters is ordered occupied, virtual. Moments run from k=0 to 2.
PINS = [
    {
        "h": 2**-18,
        "clusters": [
            {
                "poles": [-2.0000038146972656, -1.9999961853027344],
                "residues": [0.09374976158202723, 0.01041669315768727],
                "moments": [0.1041664547397145, -0.20833322736985724, 0.41666709052208684],
            },
            {
                "poles": [1.9999961853027344, 2.0000038146972656],
                "residues": [0.13020628029318215, 0.13021038639093335],
                "moments": [0.2604166666841155, 0.5208333333838945, 1.0416666668029055],
            },
        ],
    },
    {
        "h": 2**-40,
        "clusters": [
            {
                "poles": [-2.0000000000009095, -1.9999999999990905],
                "residues": [0.09374999999994316, 0.010416666666672982],
                "moments": [0.10416666666661614, -0.20833333333330806, 0.4166666666667677],
            },
            {
                "poles": [1.9999999999990905, 2.0000000000009095],
                "residues": [0.13020833333284385, 0.1302083333338228],
                "moments": [0.2604166666666667, 0.5208333333333334, 1.0416666666666667],
            },
        ],
    },
    {
        "h": 0.0,
        "clusters": [
            {
                "poles": [-2.0],
                "residues": [0.10416666666666667],
                "moments": [0.10416666666666667, -0.20833333333333334, 0.4166666666666667],
            },
            {
                "poles": [2.0],
                "residues": [0.2604166666666667],
                "moments": [0.2604166666666667, 0.5208333333333334, 1.0416666666666667],
            },
        ],
    },
]


def model(h):
    """Expand the positive Coulomb metric in pair order 00, 01, 02, 11, 12, 22."""
    a, b = ((1.5 + np.array([-h, h])) ** 2 - 1) / 4
    metric = np.eye(6)
    metric[0, 1:3] = metric[1:3, 0] = [1 / 8, -1 / 4]
    metric[1:3, 1:3] = np.array([[a + b, a - b], [a - b, a + b]]) / 2
    if np.linalg.eigvalsh(metric)[0] <= 0:
        raise ValueError("Coulomb metric must be positive definite")
    pair = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])
    return np.array([-0.5, 0.5, 0.5]), metric[pair[:, :, None, None], pair]


def basis(w, h):
    """Columns for the two scaled numerators A*t + B, in cluster order."""
    t = (w[:, None] - CENTERS) / RADIUS
    denominator = t**2 - (h / RADIUS) ** 2
    return np.stack((t / denominator, 1 / denominator), axis=-1).reshape(len(w), -1)


def fit(w, sigma, h):
    """Use only frequencies, self-energy samples and known support."""
    matrix = basis(w, h)
    target = RADIUS * sigma
    np.testing.assert_array_equal(np.isfinite(target), True)
    coeff, _, rank, singular = np.linalg.lstsq(matrix, target, rcond=None)
    np.testing.assert_array_equal(np.isfinite(coeff), True)
    np.testing.assert_equal(rank, matrix.shape[1])
    np.testing.assert_array_less(singular[0] / singular[-1], 5)
    np.testing.assert_array_less(np.max(np.abs(matrix @ coeff - target)), ATOL)
    total, skew = coeff.reshape(-1, 2).T
    if h == 0:
        np.testing.assert_array_less(np.max(np.abs(skew)), ATOL)
    first = CENTERS * total + RADIUS * skew
    second = (CENTERS**2 + h**2) * total + 2 * CENTERS * RADIUS * skew
    return coeff, np.column_stack((total, first, second))


class TestPoleStability(unittest.TestCase):
    def test_regenerate_pin(self):
        script = Path(__file__).with_name("pin.py")
        output = subprocess.check_output([sys.executable, "-B", script])
        np.testing.assert_equal(json.loads(output), PINS)

    def test_cluster_fit(self):
        for case in PINS:
            with self.subTest(h=case["h"]):
                self.check_cluster_fit(case["h"], case["clusters"])

    @staticmethod
    def check_cluster_fit(h, clusters):
        eps, eri = model(h)
        _, omega, xy = modes(eps, eri, 1)
        energies, weights = poles(0, eps, eri, 1, omega, xy)
        np.testing.assert_equal(energies.shape, (3, 2))
        np.testing.assert_equal(weights.shape, energies.shape)
        np.testing.assert_array_equal(np.isfinite(weights), True)
        np.testing.assert_array_equal(weights >= 0, True)
        # Occupied energies decrease with mode index. Both virtual rows coincide.
        for row, cluster in zip(energies, (clusters[0], clusters[1], clusters[1]), strict=True):
            expected = cluster["poles"] if h else cluster["poles"] * 2
            np.testing.assert_allclose(np.sort(row), expected, rtol=0, atol=ATOL)

        sigma = np.array([correlation(w, energies, weights)[0] for w in SAMPLES])
        coeff, moments = fit(SAMPLES, sigma, h)
        reference = np.array([cluster["moments"] for cluster in clusters])
        np.testing.assert_allclose(moments, reference, rtol=0, atol=ATOL)
        held = np.array([correlation(w, energies, weights)[0] for w in HELD_OUT])
        np.testing.assert_allclose(basis(HELD_OUT, h) @ coeff, RADIUS * held, rtol=0, atol=ATOL)

        if h == 2**-18:
            total, skew = coeff.reshape(-1, 2).T
            difference = RADIUS * skew / h
            resolved = np.column_stack((total - difference, total + difference)) / 2
            np.testing.assert_array_equal(resolved >= 0, True)
            np.testing.assert_allclose(resolved, [cluster["residues"] for cluster in clusters], rtol=0, atol=5e-11)

        # Keep the pole locations fixed. Occupied M1 detects a swap for either nonzero splitting.
        swapped = weights.copy()
        swapped[0] = weights[0, ::-1]
        perturbed = np.array([correlation(w, energies, swapped)[0] for w in SAMPLES])
        _, changed = fit(SAMPLES, perturbed, h)
        np.testing.assert_allclose(changed[1], reference[1], rtol=0, atol=ATOL)
        if h:
            np.testing.assert_allclose(changed[0, 0], reference[0, 0], rtol=0, atol=ATOL)
            np.testing.assert_array_less(ATOL, abs(changed[0, 1] - reference[0, 1]))
        else:
            np.testing.assert_allclose(changed[0], reference[0], rtol=0, atol=ATOL)
