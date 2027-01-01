"""Regression and identifiability checks for the synthetic CPU fit."""

import json
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from anisotropy import fit
from numpy.testing import assert_allclose, assert_raises_regex


class TestAnisotropy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = Path(__file__).with_name("pin.py")
        cls.reference = json.loads(subprocess.check_output([sys.executable, "-B", pin]))
        directions = np.array(cls.reference["directions"], dtype=float)
        cls.n = directions / np.linalg.vector_norm(directions, axis=1, keepdims=True)
        cls.energies = np.array([float(Fraction(e)) for e in cls.reference["energies_mev"]])

    def test_spectral_model(self):
        ref = self.reference
        result = fit(self.n, self.energies)
        assert result.rank == 6
        assert result.singular_values.shape == (6,)
        assert result.singular_values[-1] > 1e-12 * result.singular_values[0]
        expected = [[float(Fraction(e)) for e in row] for row in ref["tensor_mev"]]
        assert_allclose(result.offset, float(ref["offset_mev"]), atol=1e-12, rtol=0)
        assert_allclose(result.tensor, expected, atol=1e-12, rtol=0)
        assert_allclose(result.tensor, result.tensor.T, atol=1e-12, rtol=0)
        assert_allclose(result.tensor.trace(), 0, atol=1e-12, rtol=0)
        assert_allclose(result.spectrum, ref["spectrum_mev"], atol=1e-12, rtol=0)
        assert_allclose(result.minimum_energy, float(ref["minimum_mev"]), atol=1e-12, rtol=0)
        axis = np.array(ref["easy_direction"]) / 3
        basis = result.minimum_space
        assert basis.shape == (3, 1)
        assert_allclose(basis @ basis.T, np.outer(axis, axis), atol=1e-12, rtol=0)
        direction = np.array(ref["held_out_direction"]) / np.sqrt(3)
        predicted = result.offset + direction @ result.tensor @ direction
        held_out = Fraction(ref["held_out_mev"])
        assert held_out == Fraction(31, 9)
        assert_allclose(predicted, float(held_out), atol=1e-12, rtol=0)

    def test_full_rank_can_miss_higher_order_anisotropy(self):
        # The extra 27 x² y² z² meV vanishes on all nine training directions.
        energies = self.energies + 27 * np.prod(self.n, axis=1) ** 2
        result = fit(self.n, energies)
        assert result.rank == 6
        direction = np.array(self.reference["held_out_direction"]) / np.sqrt(3)
        observed = float(Fraction(self.reference["held_out_mev"])) + 27 * np.prod(direction) ** 2
        predicted = result.offset + direction @ result.tensor @ direction
        assert_allclose(observed - predicted, 1, atol=1e-12, rtol=0)

    def test_isotropic_shift(self):
        original = fit(self.n, self.energies)
        shifted = fit(self.n, self.energies + 5)
        assert_allclose(shifted.offset, original.offset + 5, atol=1e-12, rtol=0)
        assert_allclose(shifted.tensor, original.tensor, atol=1e-12, rtol=0)
        assert_allclose(shifted.minimum_energy, original.minimum_energy + 5, atol=1e-12, rtol=0)

    def test_shift_preserves_degenerate_minima(self):
        # Cartesian axes and positive bisectors give exactly representable energies.
        n = self.n[[0, 1, 2, 3, 5, 7]]
        shift = 100_000.0
        for energies, spectrum, projector in (
            (np.zeros(6), [0, 0, 0], np.eye(3)),
            (np.array([-1, -1, 2, -1, 0.5, 0.5]), [-1, -1, 2], np.diag([1, 1, 0])),
        ):
            with self.subTest(spectrum=spectrum):
                result = fit(n, energies + shift)
                basis = result.minimum_space
                assert_allclose(basis @ basis.T, projector, atol=1e-12, rtol=0)
                assert_allclose(result.tensor, np.diag(spectrum), atol=1e-12, rtol=0)
                assert_allclose(result.spectrum, spectrum, atol=1e-12, rtol=0)
                assert_allclose(result.offset, shift, atol=1e-12, rtol=0)
                assert_allclose(result.minimum_energy, shift + spectrum[0], atol=1e-12, rtol=0)

    def test_easy_plane(self):
        result = fit(self.n, 3 * self.n[:, 2] ** 2 - 1)
        assert_allclose(result.spectrum, [-1, -1, 2], atol=1e-12, rtol=0)
        basis = result.minimum_space
        assert basis.shape == (3, 2)
        assert_allclose(basis @ basis.T, np.diag([1, 1, 0]), atol=1e-12, rtol=0)

    def test_plane_cannot_identify_normal_coupling(self):
        phi = np.arange(12) * np.pi / 6
        plane = np.column_stack((np.cos(phi), np.sin(phi), np.zeros_like(phi)))
        bisector = np.array([1, 0, 1]) / np.sqrt(2)
        coupling = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]])
        rotation = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
        for frame in (np.eye(3), rotation):
            with self.subTest(frame=frame):
                n = plane @ frame
                probe = bisector @ frame
                delta = frame.T @ coupling @ frame
                assert_allclose(np.sum((n @ delta) * n, axis=1), 0, atol=1e-12, rtol=0)
                assert_allclose(probe @ delta @ probe, 1, atol=1e-12, rtol=0)
                with assert_raises_regex(ValueError, "Unidentifiable.*rank 3"):
                    fit(n, np.cos(2 * phi))

    def test_nearly_coplanar_design_loses_numerical_rank(self):
        n = self.n.copy()
        n[2] = [1, 1, 1]
        n[:, 2] *= 1e-14
        n /= np.linalg.vector_norm(n, axis=1, keepdims=True)
        with assert_raises_regex(ValueError, "Unidentifiable.*rank 3"):
            fit(n, np.zeros(len(n)))

    def test_too_few_directions(self):
        with assert_raises_regex(ValueError, "Unidentifiable.*six"):
            fit(self.n[:5], self.energies[:5])

    def test_invalid_inputs(self):
        n, e = self.n, self.energies
        for directions, energies, reason in (
            (n[:, :2], e, "shape"),
            (n[0], e, "shape"),
            (n, e[:, None], "shape"),
            (n, e[:-1], "shape"),
            (n.astype(np.float32), e, "float64"),
            (n, e.astype(complex), "float64"),
            (n * np.nan, e, "finite"),
            (n, e * np.inf, "finite"),
            (n * (1 + 2e-12), e, "unit"),
        ):
            with self.subTest(reason=reason, shape=directions.shape), assert_raises_regex(ValueError, reason):
                fit(directions, energies)
