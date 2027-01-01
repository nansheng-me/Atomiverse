"""Regression pins from the exact spin determinants printed by pin.py (Hartree)."""

import unittest
from fractions import Fraction

import numpy as np
from model import ENERGY_100, correlation, integrals
from pin import spin_doubles

ATOL = 1e-12
BOTH = -0.0015984188276061881
CASES = (
    ("full", (0, 1, 2), (3, 4, 5, 6), -0.01537186238352972),
    ("frozen", (1, 2), (3, 4, 5, 6), -0.010601269832217737),
    ("window", (0, 1, 2), (4, 5), -0.0030830648408246425),
    ("both", (1, 2), (4, 5), BOTH),
)
PERMUTATION = (1, 2, 0, 5, 6, 4, 3)


def reordered(labels):
    """Apply a new-to-old permutation to the energies and all four OVOV axes."""
    occ = labels[:3]
    vir = np.array(labels[3:]) - 3
    return np.array(ENERGY_100)[list(labels)] / 100, integrals()[np.ix_(occ, vir, occ, vir)]


class ActiveWindow(unittest.TestCase):
    def test_energy_and_spin_pins_in_both_orders(self):
        for labels in (tuple(range(7)), PERMUTATION):
            eps, ovov = reordered(labels)
            for case, occupied, virtual, expected in CASES:
                with self.subTest(case=case, labels=labels):
                    # Visit spin orbitals in storage order, retaining their original identities.
                    exact = spin_doubles([i for i in labels if i in occupied], [a for a in labels if a in virtual])
                    dense = correlation(eps, ovov, labels, occupied, virtual)
                    np.testing.assert_allclose([float(sum(exact)), sum(dense)], expected, rtol=0, atol=ATOL)
                    spin_pin = tuple(map(float, exact))
                    np.testing.assert_allclose(dense, spin_pin, rtol=0, atol=ATOL)
                    if case == "both":
                        assert sum(exact) == Fraction(-150945544202151379, 94434288182284050000)
                        for parts in (spin_pin, dense):
                            np.testing.assert_allclose(
                                parts, [-0.0015356737295669724, -0.00006274509803921569], rtol=0, atol=ATOL
                            )

    def test_stale_positions_change_energy(self):
        inverse = np.argsort(PERMUTATION)
        np.testing.assert_array_equal(inverse[[1, 2]], [0, 1])
        np.testing.assert_array_equal(np.sort(inverse[[4, 5]] - 3), [0, 2])
        eps, ovov = reordered(PERMUTATION)
        # Deliberately treat the permuted storage as the original order.
        stale = sum(correlation(eps, ovov, range(7), (1, 2), (4, 5)))
        exact = sum(spin_doubles((2, 0), (6, 4)))
        np.testing.assert_allclose([stale, float(exact)], -0.001409729434694027, rtol=0, atol=ATOL)
        assert abs(stale - BOTH) > 1e-4

    def test_rejects_duplicate_or_wrong_block_labels(self):
        eps, ovov = reordered(PERMUTATION)
        for occupied, virtual in (((1, 1), (4, 5)), ((1, 2), (0, 5))):
            with np.testing.assert_raises(ValueError):
                correlation(eps, ovov, PERMUTATION, occupied, virtual)

    def test_rejects_non_vector_selections(self):
        eps, ovov = reordered(PERMUTATION)
        for occupied, virtual in (
            ([[1, 1], [2, 4]], (4, 5)),
            ((1, 2), [[4, 4], [5, 0]]),
            ([[1], [2]], (4, 5)),
            ((1, 2), [[4], [5]]),
            (1, (4, 5)),
            ((1, 2), 4),
        ):
            with self.subTest(occupied=occupied, virtual=virtual), np.testing.assert_raises(ValueError):
                correlation(eps, ovov, PERMUTATION, occupied, virtual)

    def test_rejects_invalid_storage_labels_before_selection(self):
        eps, ovov = reordered(tuple(range(7)))
        duplicate = (0, 1, 2, 4, 4, 5, 6)
        for labels, virtual in (
            (duplicate, (4, 3)),  # Two matches for 4 would hide the missing 3.
            (duplicate, (4, 4)),
            ((0, 1, 2, 0, 4, 5, 6), (4, 5)),
            (range(6), (4, 5)),
            (range(8), (4, 5)),
            (np.arange(7)[:, None], (4, 5)),
        ):
            with (
                self.subTest(labels=labels, virtual=virtual),
                np.testing.assert_raises_regex(ValueError, "storage labels"),
            ):
                correlation(eps, ovov, labels, (1, 2), virtual)
