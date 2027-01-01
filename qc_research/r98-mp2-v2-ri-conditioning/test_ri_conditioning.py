"""Regression checks for strict absolute selection of auxiliary modes."""

import unittest

import numpy as np
import pin
from ri_conditioning import correlation_energy, ri_factors

GRAM_ATOL = 1e-11
ENERGY_ATOL = 1e-12
# Exact ordered sums of products of the retained rational mode contributions.
EXACT_ENERGIES = (-429367667 / 213689548800, -1446689 / 1453670400, -43 / 114688)


def check_results(metric, rows, cutoff, expected_rank):
    """Compare every integral and the resulting correlation energy to the dense pin."""
    rank, gram, energy = pin.dense_reference(metric, rows, pin.OCC, pin.VIR, cutoff)
    factors = ri_factors(metric, rows, cutoff)
    assert rank == expected_rank
    assert factors.shape == (len(rows), expected_rank)
    grams = np.stack([gram, factors @ factors.T])
    energies = np.array([energy, correlation_energy(factors, pin.OCC, pin.VIR)])
    assert np.isfinite(grams).all()
    assert np.isfinite(energies).all()
    np.testing.assert_allclose(grams[1], grams[0], rtol=0, atol=GRAM_ATOL)
    np.testing.assert_allclose(energies[1], energies[0], rtol=0, atol=ENERGY_ATOL)
    return grams, energies


class TestRIConditioning(unittest.TestCase):
    def test_cutoff_scan(self):
        for cutoff, rank, exact in zip(pin.CUTOFFS, (3, 2, 1), EXACT_ENERGIES, strict=True):
            with self.subTest(cutoff=cutoff):
                grams, energies = check_results(pin.METRIC, pin.ROWS, cutoff, rank)
                modes = pin.C[:, :rank]
                analytic = (modes / pin.SPECTRUM[:rank]) @ modes.T
                for gram in grams:
                    np.testing.assert_allclose(gram, analytic, rtol=0, atol=GRAM_ATOL)
                np.testing.assert_allclose(energies, exact, rtol=0, atol=ENERGY_ATOL)

    def test_discarded_and_null_modes_leave_both_paths_unchanged(self):
        cutoff = pin.CUTOFFS[1]
        base_grams, base_energies = check_results(pin.METRIC, pin.ROWS, cutoff, 2)
        for mode in ("null", "discarded"):
            with self.subTest(mode=mode):
                rows = pin.ROWS + pin.PERTURBATIONS[mode]
                grams, energies = check_results(pin.METRIC, rows, cutoff, 2)
                np.testing.assert_allclose(grams, base_grams, rtol=0, atol=GRAM_ATOL)
                np.testing.assert_allclose(energies, base_energies, rtol=0, atol=ENERGY_ATOL)

    def test_including_or_perturbing_a_near_threshold_mode_changes_energy(self):
        cutoff = pin.CUTOFFS[1]
        _, base = check_results(pin.METRIC, pin.ROWS, cutoff, 2)
        _, included = check_results(pin.METRIC, pin.ROWS, pin.CUTOFFS[0], 3)
        rows = pin.ROWS + pin.PERTURBATIONS["retained"]
        _, perturbed = check_results(pin.METRIC, rows, cutoff, 2)
        np.testing.assert_allclose(perturbed, -0.01561430225171258, rtol=0, atol=ENERGY_ATOL)
        assert (np.abs(included - base) > 1e-4).all()
        assert (np.abs(perturbed - base) > 1e-4).all()

    def test_mode_exactly_at_cutoff_is_excluded(self):
        cutoff = pin.CUTOFFS[1]
        spectrum = pin.SPECTRUM.copy()
        spectrum[2] = cutoff
        _, energies = check_results(np.diag(spectrum), pin.C, cutoff, 2)
        np.testing.assert_allclose(energies, EXACT_ENERGIES[1], rtol=0, atol=ENERGY_ATOL)

    def test_no_retained_modes(self):
        grams, energies = check_results(np.diag(pin.SPECTRUM), pin.C, pin.SPECTRUM[0], 0)
        np.testing.assert_array_equal(grams, 0)
        np.testing.assert_array_equal(energies, 0)

    def test_invalid_cutoff(self):
        for cutoff in (-1, np.inf, np.nan):
            with self.subTest(cutoff=cutoff), np.testing.assert_raises_regex(ValueError, "cutoff"):
                ri_factors(pin.METRIC, pin.ROWS, cutoff)
