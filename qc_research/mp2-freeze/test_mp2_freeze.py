"""Frozen occupied orbitals in a real, canonical restricted MP2 calculation."""

import unittest
from fractions import Fraction
from itertools import permutations

import numpy as np
import pin


def frozen_slots(order, frozen):
    """Return current slots in ascending order for the given original occupied labels."""
    excluded = np.zeros(len(order), dtype=bool)
    excluded[list(frozen)] = True
    return np.flatnonzero(excluded[list(order)])


def correlation_energy(occupied, virtual, ovov, slots):
    """Return the unscaled correlation energy in Ha for current-order float64 inputs."""
    keep = np.ones(len(occupied), dtype=bool)
    keep[list(slots)] = False
    active = np.flatnonzero(keep)
    gaps = occupied[active, None] - virtual
    energy = 0.0
    for i, gap in zip(active, gaps, strict=True):
        # Advanced indexing gathers the active j blocks into (j, a, b).
        direct = ovov[i, :, active, :]
        amplitudes = gaps[:, None, :] + gap[:, None]
        np.divide(direct, amplitudes, out=amplitudes)
        energy += 2 * np.einsum("jab,jab->", amplitudes, direct)
        energy -= np.einsum("jab,jba->", amplitudes, direct)
    return float(energy)


def reordered_model(order):
    """Relabel the occupied energies and both occupied ERI axes, keeping virtuals fixed."""
    occupied = np.asarray(pin.OCCUPIED, dtype=np.float64)
    virtual = np.asarray(pin.VIRTUAL, dtype=np.float64)
    ovov = np.asarray(pin.INTEGRALS, dtype=np.float64).reshape((occupied.size, virtual.size) * 2)
    return occupied[list(order)], virtual, ovov.take(order, axis=0).take(order, axis=2)


# Exact Hartree output of pin.py (unordered spin pairs in the original labeling).
PINS = {
    (): Fraction(-222599187463, 14774515531776),
    (0,): Fraction(-17852551, 1211105280),
    (0, 1): Fraction(-913301, 73400320),
    (1,): Fraction(-9226962289, 724240957440),
}


def check_energy(actual, frozen):
    np.testing.assert_equal(np.isfinite(actual), True)
    np.testing.assert_allclose(actual, float(PINS[frozen]), atol=1e-12, rtol=0, equal_nan=False)


class TestFrozenCore(unittest.TestCase):
    def test_exact_spin_pairs(self):
        for frozen, expected in PINS.items():
            with self.subTest(frozen=frozen):
                np.testing.assert_equal(pin.spin_pair_energy(frozen), expected)
                np.testing.assert_equal(pin.spin_pair_energy(iter(frozen)), expected)

    def test_frozen_slots(self):
        for order in permutations(range(len(pin.OCCUPIED))):
            for frozen in PINS:
                with self.subTest(order=order, frozen=frozen):
                    expected = sorted(order.index(label) for label in frozen)
                    np.testing.assert_array_equal(frozen_slots(order, frozen), expected)

    def test_permutation_invariance(self):
        for order in permutations(range(len(pin.OCCUPIED))):
            model = reordered_model(order)
            for frozen in PINS:
                with self.subTest(order=order, frozen=frozen):
                    energy = correlation_energy(*model, frozen_slots(order, frozen))
                    check_energy(energy, frozen)

    def test_stale_slot_freezes_the_wrong_orbital(self):
        order = (1, 2, 0, 3)
        model = reordered_model(order)
        slots = frozen_slots(order, (0,))
        np.testing.assert_array_equal(slots, [2])
        check_energy(correlation_energy(*model, slots), (0,))

        stale = correlation_energy(*model, [0])
        check_energy(stale, (1,))
        np.testing.assert_array_less(1e-8, abs(stale - float(PINS[(0,)])))
        with np.testing.assert_raises(AssertionError):
            check_energy(stale, (0,))
