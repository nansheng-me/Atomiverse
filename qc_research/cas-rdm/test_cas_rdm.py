"""Fixed-sector regression, independent density pins and diagnostic controls."""

import json
import unittest
from functools import partial
from pathlib import Path

import numpy as np
from cas_rdm import rdm_residuals
from pin import CASES, dense_rdms

assert_close = partial(np.testing.assert_allclose, atol=1e-12, rtol=0, equal_nan=False, strict=True)


class TestCasRdm(unittest.TestCase):
    def test_doubly_occupied_orbital(self):
        m, _, terms = CASES[0]
        one, two = dense_rdms(m, terms)
        assert_close(one, [[2.0]])
        assert_close(two, [[[[2.0]]]])

    def test_single_electron(self):
        m, _, terms = CASES[1]
        one, two = dense_rdms(m, terms)
        assert_close(one, [[0.5, -0.5], [-0.5, 0.5]])
        assert_close(two, np.zeros((2,) * 4))

    def test_correlated_reference(self):
        # Offline direct_spin1.make_rdm1 and reordered make_rdm12, see README.
        pin = json.loads(Path(__file__).with_name("pyscf.json").read_text())
        m, sector, terms = CASES[2]
        np.testing.assert_array_equal(sector, pin["nelec"])
        one, two = dense_rdms(m, terms)
        assert_close(one, pin["gamma"])
        assert_close(two, pin["Gamma"])

    def test_fixed_sector_contraction_and_counts(self):
        for m, sector, terms in CASES:
            with self.subTest(m=m, sector=sector):
                one, two = dense_rdms(m, terms)
                errors = rdm_residuals(one, two, sum(sector))
                assert_close(errors.contraction, np.zeros((m, m)))
                assert_close(errors.electrons, 0.0)
                assert_close(errors.pairs, 0.0)

    def test_off_diagonal_defect_preserves_counts(self):
        m, sector, terms = CASES[2]
        one, two = dense_rdms(m, terms)
        for index in [(0, 1, 2, 2), (1, 0, 2, 2), (2, 2, 0, 1), (2, 2, 1, 0)]:
            two[index] += 1e-4
        errors = rdm_residuals(one, two, sum(sector))
        assert_close(errors.electrons, 0.0)
        assert_close(errors.pairs, 0.0)
        expected = np.zeros((m, m))
        expected[0, 1] = expected[1, 0] = 1e-4
        assert_close(errors.contraction, expected)
        with np.testing.assert_raises(AssertionError):
            assert_close(errors.contraction, np.zeros((m, m)))

    def test_common_scale_preserves_contraction(self):
        m, sector, terms = CASES[2]
        one, two = dense_rdms(m, terms)
        errors = rdm_residuals(1.01 * one, 1.01 * two, sum(sector))
        assert_close(errors.contraction, np.zeros((m, m)))
        assert_close(errors.electrons, 0.03)
        assert_close(errors.pairs, 0.06)
        for error in (errors.electrons, errors.pairs):
            with np.testing.assert_raises(AssertionError):
                assert_close(error, 0.0)

    def test_pair_trace_independent_of_one_body_trace(self):
        errors = rdm_residuals([[2]], [[[[1]]]], np.int64(2))
        assert_close(errors.electrons, 0.0)
        assert_close(errors.pairs, 1.0)
        assert_close(errors.contraction, [[1.0]])

    def test_contraction_keeps_first_pair_in_order(self):
        # A single unsymmetrized entry distinguishes transposition and pair exchange.
        two = np.zeros((2,) * 4)
        two[1, 0, 1, 1] = -0.25
        errors = rdm_residuals(np.eye(2), two, 2)
        assert_close(errors.contraction, [[1.0, 0.0], [0.25, 1.0]])

    def test_reject_invalid_sector(self):
        for n in (0, -1, 3, 1.5, 2.0, True, np.bool_(True), np.timedelta64(1, "D"), [1]):
            with self.subTest(n=n), np.testing.assert_raises(ValueError):
                rdm_residuals([[2]], [[[[2]]]], n)

    def test_reject_invalid_shapes(self):
        for shape in [(0, 0), (2,), (2, 1), (1, 1, 1)]:
            with self.subTest(one=shape), np.testing.assert_raises(ValueError):
                rdm_residuals(np.zeros(shape), np.zeros((2,) * 4), 1)
        for shape in [(2, 2), (1, 2, 2, 2), (2, 2, 1, 1)]:
            with self.subTest(two=shape), np.testing.assert_raises(ValueError):
                rdm_residuals(np.eye(2), np.zeros(shape), 1)

    def test_masked_density_entries(self):
        one, two = [[2.0]], [[[[2.0]]]]
        errors = rdm_residuals(np.ma.array(one, mask=False), np.ma.array(two, mask=False), 2)
        assert_close(errors.contraction, [[0.0]])
        assert_close(errors.electrons, 0.0)
        assert_close(errors.pairs, 0.0)

        with self.subTest(missing="gamma"), np.testing.assert_raises(ValueError):
            rdm_residuals(np.ma.array(one, mask=True), two, 2)
        with self.subTest(missing="Gamma"), np.testing.assert_raises(ValueError):
            rdm_residuals(one, np.ma.array(two, mask=True), 2)

    def test_nested_masked_density_entries(self):
        one = [np.array([1.0, 0.0]), np.ma.array([0.0, 1.0], mask=False)]
        two = np.zeros((2,) * 4)
        two[0, 0, 1, 1] = two[1, 1, 0, 0] = 1.0
        blocks = [two[0], np.ma.array(two[1], mask=False)]
        errors = rdm_residuals(one, blocks, 2)
        assert_close(errors.contraction, np.zeros((2, 2)))
        assert_close(errors.electrons, 0.0)
        assert_close(errors.pairs, 0.0)

        one[1].mask[0] = True
        with self.subTest(missing="row"), np.testing.assert_raises_regex(ValueError, "masked"):
            rdm_residuals(one, two, 2)
        blocks[1].mask[0, 0, 1] = True  # Outside both diagonal reductions.
        with self.subTest(missing="block"), np.testing.assert_raises_regex(ValueError, "masked"):
            rdm_residuals(np.eye(2), blocks, 2)
        with self.subTest(missing="nested matrix"), np.testing.assert_raises_regex(ValueError, "masked"):
            rdm_residuals(np.eye(2), (two[0], list(blocks[1])), 2)

    def test_reject_complex_and_nonfinite_entries(self):
        for bad in (np.nan, np.inf, -np.inf, 1j):
            with self.subTest(one=bad), np.testing.assert_raises(ValueError):
                rdm_residuals([[bad]], [[[[2]]]], 2)
            with self.subTest(two=bad), np.testing.assert_raises(ValueError):
                two = np.zeros((2,) * 4, dtype=type(bad))
                two[0, 1, 0, 1] = bad  # Outside both diagonal reductions.
                rdm_residuals(np.eye(2), two, 2)
