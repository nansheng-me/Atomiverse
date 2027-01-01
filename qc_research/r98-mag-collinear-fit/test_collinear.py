"""Regression against the standalone exact pair-counting pin."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from collinear import design_matrix, fit
from numpy.testing import assert_allclose, assert_array_equal, assert_equal, assert_raises, assert_raises_regex


class CollinearTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = Path(__file__).with_name("pin.py")
        cls.ref = json.loads(subprocess.check_output([sys.executable, "-B", pin]))
        i, j = np.indices((4, 4))
        fm = np.ones_like(i)
        neel = (-1) ** (i + j)
        cls.training = np.array([fm, fm, neel, neel, (-1) ** i, (-1) ** j])
        cls.energies = np.array(cls.ref["training"])
        cls.holdouts = np.array([fm, fm])
        cls.holdouts[:, 0, 0] = -1
        cls.holdouts[0, 0, 1] = -1
        cls.holdouts[1, 1, 1] = -1

    def test_fixed_measurements(self):
        assert_array_equal(self.energies, [21.03, 20.99, -59.02, -59.04, 5.02, 5.06])
        records = self.ref["patterns"]
        for name, clean, observed in (("axial", 12, 12.01), ("diagonal", 5.5, 5.48)):
            assert_equal(records[name]["clean"], clean)
            assert_equal(records[name]["observed"], observed)

    def test_shell_counts_and_reversal(self):
        names = ("fm", "neel", "rows", "columns", "axial", "diagonal")
        cells = np.concatenate((self.training[[0, 2, 4, 5]], self.holdouts))
        rows = design_matrix(cells)
        assert_array_equal(rows[:, 0], 1)
        assert_array_equal(design_matrix(-cells), rows)
        for name, sums in zip(names, rows[:, 1:], strict=True):
            with self.subTest(name=name):
                ref = self.ref["patterns"][name]
                assert_array_equal(sums, ref["sums"])
                total = np.add(ref["parallel"], ref["antiparallel"])
                assert_array_equal(total, [32, 32])
                assert_array_equal((32 + sums) / 2, ref["parallel"])
                assert_array_equal((32 - sums) / 2, ref["antiparallel"])

    def test_noisy_fit(self):
        model = fit(self.training, self.energies)
        assert_equal(model.rank, 3)
        assert_allclose(model.parameters, self.ref["parameters"], rtol=0, atol=1e-12)
        assert_allclose(model.sse, self.ref["sse"], rtol=0, atol=1e-12)

    def test_holdout_predictions(self):
        model = fit(self.training, self.energies)
        predictions = model.predict(self.holdouts)
        for name, prediction in zip(("axial", "diagonal"), predictions, strict=True):
            with self.subTest(name=name):
                ref = self.ref["patterns"][name]
                assert_allclose(prediction, ref["predicted"], rtol=0, atol=1e-12)
                error = prediction - ref["observed"]
                assert_allclose(error, ref["error"], rtol=0, atol=1e-12)
                assert abs(error) <= 0.03

    def test_large_common_bond_counts_preserve_rank(self):
        # One flip changes (B1, B2) by (-8, -8), two adjacent flips by
        # (-12, -16). Their determinant is 32 regardless of the FM cell size.
        side = 6144
        cells = np.ones((3, side, side), dtype=np.int8)
        cells[1:, 0, 0] = cells[2, 0, 1] = -1
        model = fit(cells, [0, -8, -12])
        assert_equal(model.rank, 3)
        assert_allclose(model.parameters, [-2 * side**2, 1, 0], rtol=0, atol=1e-12)
        assert_allclose(model.sse, 0, rtol=0, atol=1e-12)

    def test_two_classes_are_rank_deficient(self):
        with assert_raises_regex(ValueError, r"got rank 2$"):
            fit(self.training[:4], self.energies[:4])

    def test_double_counting_preserves_sse_but_fails_coefficient_pin(self):
        doubled = design_matrix(self.training)
        doubled[:, 1:] *= 2
        wrong, _, rank, _ = np.linalg.lstsq(doubled, self.energies, rcond=None)
        assert_equal(rank, 3)
        residuals = doubled @ wrong - self.energies
        assert_allclose(residuals @ residuals, self.ref["sse"], rtol=0, atol=1e-12)
        with assert_raises(AssertionError):
            assert_allclose(wrong, self.ref["parameters"], rtol=0, atol=1e-12)

    def test_rectangular_full_rank_without_stripes(self):
        # Of 30 bonds per shell, two flips break 6 in their shared shell
        # and 8 in the other. These three rows determine the clean parameters.
        cells = np.ones((3, 3, 5))
        cells[1:, 0, 0] = cells[1, 0, 1] = cells[2, 1, 1] = -1
        model = fit(cells, [19.25, 10.25, 3.75])
        assert_allclose(model.parameters, self.ref["generating"], rtol=0, atol=1e-12)
        assert_allclose(model.sse, 0, rtol=0, atol=1e-12)
        with assert_raises_regex(ValueError, "shape"):
            model.predict(self.holdouts)

    def test_invalid_spins_before_narrowing(self):
        for value in (0, 1.1, 257, np.nan, np.inf, 1j, 1 + 0j, "1", True):
            with self.subTest(value=value), assert_raises(ValueError):
                design_matrix(np.full((1, 4, 4), value))

    def test_invalid_cell_dimensions(self):
        for shape in ((4, 4), (0, 4, 4), (3, 2, 4), (3, 4, 2), (3, 4, 4, 1)):
            with self.subTest(shape=shape), assert_raises(ValueError):
                design_matrix(np.ones(shape))
        with assert_raises(ValueError):
            fit([np.ones((3, 4)), np.ones((4, 4))], [1, 2])

    def test_invalid_training_energies(self):
        for energies in (
            self.energies[:-1],
            self.energies[:, None],
            self.energies.astype(complex),
            self.energies.astype(str),
            np.full(6, np.nan),
            np.full(6, np.inf),
        ):
            with self.subTest(energies=energies), assert_raises(ValueError):
                fit(self.training, energies)
