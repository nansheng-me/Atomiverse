"""Spin-orbital pins and necessary fixed-particle representability conditions."""

import unittest

import numpy as np
from rdm import rdm12

TOL = 1e-12
SLATER = {37: 1}
CORRELATED = {7: 1 / 3, 25: 2j / 3, 38: -2j / 3}


def check_close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=TOL, rtol=0, equal_nan=False)


def set_pair(two, p, q, r, s, value):
    """Fill the exchange orbit of a single pinned pair element."""
    two[p, q, r, s] = two[q, p, s, r] = value
    two[q, p, r, s] = two[p, q, s, r] = -value


def check_contraction(one, two, particles):
    check_close(np.einsum("pqrq->pr", two), (particles - 1) * one)


class SpinOrbitalRDM(unittest.TestCase):
    def check_identities(self, one, two, particles):
        np.testing.assert_equal(np.isfinite(one).all(), True)
        np.testing.assert_equal(np.isfinite(two).all(), True)
        check_close(one, one.conj().T)
        check_close(two, two.transpose(2, 3, 0, 1).conj())
        check_close(two, -two.swapaxes(0, 1))
        check_close(two, -two.swapaxes(2, 3))
        check_close(one.trace(), particles)
        check_close(np.einsum("pqpq->", two), particles * (particles - 1))
        check_contraction(one, two, particles)
        occupations = np.linalg.eigvalsh(one)
        np.testing.assert_equal(occupations[0] >= -TOL, True, err_msg=str(occupations))
        np.testing.assert_equal(occupations[-1] <= 1 + TOL, True, err_msg=str(occupations))

    def check_positivity(self, one, two):
        modes = len(one)
        delta = np.eye(modes)
        row, col = np.triu_indices(modes, 1)
        p, q, r, s = row[:, None], col[:, None], row, col
        particle = two[p, q, r, s]
        hole = (
            delta[p, r] * delta[q, s]
            - delta[p, s] * delta[q, r]
            - delta[q, s] * one[r, p]
            + delta[p, s] * one[r, q]
            + delta[q, r] * one[s, p]
            - delta[p, r] * one[s, q]
            + two[r, s, p, q]
        )
        p, q, r, s = np.ogrid[:modes, :modes, :modes, :modes]
        mixed = delta[p, r] * one[q, s] - two[q, r, s, p]
        for label, matrix in (
            ("P", particle),
            ("Q", hole),
            ("G", mixed.reshape(modes**2, modes**2)),
        ):
            check_close(matrix, matrix.conj().T)
            minimum = np.linalg.eigvalsh(matrix)[0]
            np.testing.assert_equal(minimum >= -TOL, True, err_msg=f"{label} positivity failed at {minimum}")

    def test_slater_pin(self):
        # PySCF 2.15.1, pin.py line of output 1, mask 37.
        one, two = rdm12(6, SLATER)
        check_close(one, np.diag([1, 0, 1, 0, 0, 1]))
        expected = np.zeros((6,) * 4)
        for p, q in [(0, 2), (0, 5), (2, 5)]:
            set_pair(expected, p, q, p, q, 1)
        check_close(two, expected)
        self.check_identities(one, two, 3)
        self.check_positivity(one, two)

    def test_correlated_pin(self):
        # PySCF 2.15.1, pin.py line of output 2. Entries in units of 1/9.
        one, two = rdm12(6, CORRELATED)
        expected_one = np.diag([5, 5, 5, 4, 4, 4]).astype(complex)
        expected_one[0, 5], expected_one[5, 0] = -2j, 2j
        check_close(one, expected_one / 9)
        expected_two = np.zeros((6,) * 4, complex)
        for p, q, weight in (
            (0, 1, 1),
            (0, 2, 1),
            (0, 3, 4),
            (0, 4, 4),
            (1, 2, 5),
            (1, 5, 4),
            (2, 5, 4),
            (3, 4, 4),
        ):
            set_pair(expected_two, p, q, p, q, weight)
        for p, q, r, s in [(0, 1, 1, 5), (0, 2, 2, 5), (1, 2, 3, 4)]:
            set_pair(expected_two, p, q, r, s, 2j)
            set_pair(expected_two, r, s, p, q, -2j)
        check_close(two, expected_two / 9)
        self.check_identities(one, two, 3)
        self.check_positivity(one, two)

    def test_two_particle_vacuum_residual(self):
        # For N=2 each ordered pair removes directly to the vacuum.
        one, two = rdm12(4, {12: (1 + 1j) / 2, 3: (1 - 1j) / 2})
        check_close(one, np.eye(4) / 2)
        check_close(two[0, 1, 2, 3], 0.5j)
        self.check_identities(one, two, 2)
        self.check_positivity(one, two)

    def test_mapping_preserves_mask_amplitude_pairs(self):
        class SortedMasks(dict):
            def __iter__(self):
                return iter(sorted(self.keys()))

        # Only |01> contributes to occupations 0 and 1, with weight 0.6².
        state = SortedMasks({12: 0.8, 3: 0.6})
        for mapping in (state, dict(state.items())):
            one, two = rdm12(4, mapping)
            check_close(one, np.diag([0.36, 0.36, 0.64, 0.64]))
            check_close(two[0, 1, 0, 1], 0.36)
            check_close(two[2, 3, 2, 3], 0.64)

    def test_unphysical_coherence_preserves_linear_identities(self):
        one, two = rdm12(6, CORRELATED)
        set_pair(two, 0, 1, 3, 4, 1)
        set_pair(two, 3, 4, 0, 1, 1)
        self.check_identities(one, two, 3)
        minor = two[0, 1, 0, 1] * two[3, 4, 3, 4] - abs(two[0, 1, 3, 4]) ** 2
        check_close(minor, 4 / 81 - 1)
        with np.testing.assert_raises_regex(AssertionError, "P positivity"):
            self.check_positivity(one, two)

    def test_single_defect_breaks_exchange_and_contraction(self):
        one, two = rdm12(6, CORRELATED)
        two[0, 1, 0, 1] = 0
        for axes in [(0, 1), (2, 3)]:
            with np.testing.assert_raises(AssertionError):
                check_close(two, -two.swapaxes(*axes))
        with np.testing.assert_raises(AssertionError):
            check_contraction(one, two, 3)

    def test_invalid_inputs(self):
        for modes, state in (
            (1, {1: 1}),
            (3.5, {3: 1}),
            (3, {}),
            (3, {-3: 1}),
            (3, {9: 1}),
            (3, {3.0: 1}),
            (3, {1: 1}),
            (3, {3: 1, 7: 0}),
            (3, {3: [1]}),
            (3, {3: np.nan}),
            (3, {3: np.inf * 1j}),
            (2, {3: 1e300 + 1e300j}),
            (2, {3: 10**309}),
            (3, {3: 1 + 1e-10}),
        ):
            with self.subTest(modes=modes, state=state), np.testing.assert_raises(ValueError):
                rdm12(modes, state)
