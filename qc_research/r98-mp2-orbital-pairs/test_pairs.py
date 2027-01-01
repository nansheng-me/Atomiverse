"""Water/STO-3G ordered MP2 pairs against frozen-subset PySCF results."""

import json
import unittest
from pathlib import Path

import numpy as np
from pairs import closed_shell_pairs, spin_pairs

WATER = json.loads(Path(__file__).with_name("water.json").read_text())
EPS = np.array(WATER["eps_Ha"])
OVOV = np.array(WATER["ovov_Ha"])
REFERENCE = np.array(WATER["pairs_os_ss_Ha"])
TOTALS = np.array(WATER["os_ss_Ha"])
METHODS = (closed_shell_pairs, spin_pairs)
CYCLE = [2, 0, 1, 4, 3]


def check_energy(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False)


def check_invariants(pairs):
    assert pairs.shape == (2, 5, 5)
    assert np.isfinite(pairs).all()
    check_energy(pairs, pairs.swapaxes(1, 2))
    check_energy(pairs[1].diagonal(), 0.0)
    assert np.max(np.abs(np.triu(pairs[1], k=1))) > 1e-8
    check_energy(pairs.sum(axis=(1, 2)), TOTALS)
    check_energy(pairs.sum(), WATER["corr_Ha"])


def check_pairs(pairs, expected):
    check_invariants(pairs)
    check_energy(pairs, expected)
    check_energy(pairs.sum(axis=0), expected.sum(axis=0))


class TestPairs(unittest.TestCase):
    def test_water_reference(self):
        assert WATER["nocc"] == 5
        assert EPS.shape == (7,)
        assert OVOV.shape == (5, 2, 5, 2)
        assert TOTALS.shape == (2,)
        assert np.isscalar(WATER["corr_Ha"])
        for data in (EPS, OVOV, TOTALS, WATER["corr_Ha"]):
            assert np.isfinite(data).all()
        np.testing.assert_allclose(TOTALS, [-0.033515820085086, -0.002029831561832], atol=1e-8, rtol=0, equal_nan=False)
        check_invariants(REFERENCE)

    def test_water_pair_energies(self):
        for method in METHODS:
            with self.subTest(method=method.__name__):
                check_pairs(method(EPS, OVOV), REFERENCE)

    def test_common_energy_shift_at_small_gaps(self):
        splitting = 2.0**-52
        for gap in (2.0**-20, splitting):
            eps = np.array([-splitting, 0.0, gap])
            ovov = np.full((2, 1, 2, 1), np.sqrt(gap) / 4)
            # One virtual gives OS = g² / Δ and zero antisymmetrized integral.
            expected = [-gap / (16 * (splitting + 2 * gap)), 0.0]
            for shift in (0.0, -1.0):
                np.testing.assert_array_equal((eps + shift) - shift, eps)
                for method in METHODS:
                    with self.subTest(method=method.__name__, gap=gap, shift=shift):
                        check_energy(method(eps + shift, ovov)[:, 0, 1], expected)

    def test_occupied_permutation(self):
        for p in ([1, 0, 2, 3, 4], CYCLE):
            eps = np.concatenate((EPS[p], EPS[5:]))
            ovov = OVOV[p][:, :, p, :]
            expected = np.stack([channel[np.ix_(p, p)] for channel in REFERENCE])
            for method in METHODS:
                with self.subTest(method=method.__name__, permutation=p):
                    # Each spatial orbital supplies both spin partners.
                    check_pairs(method(eps, ovov), expected)

    def test_wrong_labels_and_inconsistent_inputs(self):
        eps = np.concatenate((EPS[CYCLE], EPS[5:]))
        expected = REFERENCE[:, CYCLE][:, :, CYCLE]
        for method in METHODS:
            with self.subTest(method=method.__name__):
                stale = method(EPS, OVOV)
                check_energy(stale.sum(axis=(1, 2)), TOTALS)
                check_energy(stale.sum(), WATER["corr_Ha"])
                for wrong in (stale, method(eps, OVOV)):
                    assert np.isfinite(wrong).all()
                    assert (np.max(np.abs(wrong - expected), axis=(1, 2)) > 1e-8).all()
                    with np.testing.assert_raises(AssertionError):
                        check_energy(wrong, expected)

    def test_invalid_orbitals(self):
        for method in METHODS:
            with self.subTest(method=method.__name__):
                for eps, ovov in (
                    (EPS[:-1], OVOV),
                    (EPS, OVOV[:, :, :-1, :]),
                    (EPS, OVOV * 1j),
                    (EPS, OVOV * np.nan),
                    (EPS[::-1], OVOV),
                ):
                    with np.testing.assert_raises(ValueError):
                        method(eps, ovov)
