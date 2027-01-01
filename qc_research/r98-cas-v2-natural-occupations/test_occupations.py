"""Closed forms and independent Slater checks for two-electron singlets."""

import math
import unittest

import numpy as np
from occupations import natural_occupations
from pin import cases, slater_reference

ATOL = 1e-12
ROTATION = np.array([[3, -4], [4, 3]]) / 5


class NaturalOccupationsTest(unittest.TestCase):
    def check_state(self, amplitudes, name, density, expected, entropy):
        coefficients = cases()[name]
        np.testing.assert_allclose(amplitudes, coefficients, rtol=0, atol=ATOL)
        dm, reference, reference_entropy = slater_reference(coefficients)
        np.testing.assert_allclose(dm, density, rtol=0, atol=ATOL)
        occupations, actual_entropy = natural_occupations(amplitudes)
        for spectrum in (occupations, reference):
            np.testing.assert_allclose(spectrum, expected, rtol=0, atol=ATOL)
            np.testing.assert_allclose(spectrum.sum(), 2, rtol=0, atol=ATOL)
        np.testing.assert_allclose(occupations, reference, rtol=0, atol=ATOL)
        np.testing.assert_allclose(actual_entropy, entropy, rtol=0, atol=ATOL)
        np.testing.assert_allclose(reference_entropy, entropy, rtol=0, atol=ATOL)
        np.testing.assert_allclose(actual_entropy, reference_entropy, rtol=0, atol=ATOL)
        return dm, occupations, actual_entropy

    def test_single_pair(self):
        self.check_state(np.diag([1, 0]), "single_pair", np.diag([2, 0]), [2, 0], 0)

    def test_single_pair_spread_over_three_orbitals(self):
        orbital = np.array([1, 2, -2]) / 3
        projector = np.outer(orbital, orbital)
        self.check_state(projector, "delocalized_pair", 2 * projector, [2, 0, 0], 0)

    def test_unequal_pairs_need_the_density_spectrum(self):
        a = np.diag([0.8, -0.6])
        expected = [1.28, 0.72]
        entropy = -0.64 * math.log(0.64) - 0.36 * math.log(0.36)
        self.check_state(a, "unequal", np.diag(expected), expected, entropy)
        dm, occupations, _ = self.check_state(
            ROTATION @ a @ ROTATION.T,
            "rotated_unequal",
            [[0.9216, 0.2688], [0.2688, 1.0784]],
            expected,
            entropy,
        )
        diagonal = np.sort(dm.diagonal())[::-1]
        np.testing.assert_allclose(diagonal.sum(), 2, rtol=0, atol=ATOL)
        np.testing.assert_array_less(0.1, np.max(abs(diagonal - occupations)))

    def test_degenerate_singlet_is_rotation_invariant(self):
        a = np.diag([1, -1]) / math.sqrt(2)
        for name, state in (
            ("delta_0.0", a),
            ("rotated_equal", ROTATION @ a @ ROTATION.T),
            ("open_shell", np.array([[0, 1], [1, 0]]) / math.sqrt(2)),
        ):
            with self.subTest(name=name):
                self.check_state(state, name, np.eye(2), [1, 1], math.log(2))

    def test_symmetry_noise_preserves_degenerate_occupations(self):
        pair = 1 / math.sqrt(8)
        a = np.kron([[pair, 4e-13], [-4e-13, -pair]], np.ones((2, 2)))
        _, reference, _ = slater_reference(a)
        occupations, _ = natural_occupations(a)
        np.testing.assert_allclose(occupations, reference, rtol=0, atol=ATOL)

    def test_entropy_approaches_log_two_from_below(self):
        previous = 0.0
        for delta in (0.01, 0.0001, 0.0):
            p, q = 0.5 + delta, 0.5 - delta
            expected = [1 + 2 * delta, 1 - 2 * delta]
            _, _, entropy = self.check_state(
                np.diag([math.sqrt(p), -math.sqrt(q)]),
                f"delta_{delta}",
                np.diag(expected),
                expected,
                -p * math.log(p) - q * math.log(q),
            )
            np.testing.assert_array_less(previous, entropy)
            if delta:
                np.testing.assert_array_less(entropy, math.log(2))
            else:
                np.testing.assert_allclose(entropy, math.log(2), rtol=0, atol=ATOL)
            previous = entropy

    def test_rejects_invalid_amplitudes(self):
        for a in (
            1,
            [1, 0],
            np.empty((0, 0)),
            np.ones((1, 2)),
            np.ones((1, 1, 1)),
            [["1"]],
            [[1 + 1j]],
            [[math.inf]],
            [[math.nan]],
            [[0, 1], [0, 0]],
            [[0]],
            np.eye(2),
        ):
            with self.subTest(amplitudes=a), np.testing.assert_raises(ValueError):
                natural_occupations(a)
