"""CPU regressions against the live, independent determinant expansion."""

import unittest

import numpy as np
from density import densities
from pin import check, model, reference


class DensityTest(unittest.TestCase):
    reference_dm = np.diag([2, 2, 0, 0, 0])

    @classmethod
    def setUpClass(cls):
        inputs = model()
        cls.expected_u, cls.expected_d, cls.norm = reference(*inputs)
        cls.unrelaxed, cls.full = densities(*inputs)

    def test_unrelaxed(self):
        check(self.unrelaxed, self.expected_u)
        check(self.unrelaxed[:2, 2:], 0)
        assert abs(self.unrelaxed[0, 1]) > 1e-12
        assert abs(self.unrelaxed[2, 3]) > 1e-12

    def test_full(self):
        check(self.full, self.expected_d)
        assert np.max(abs(self.full[:2, 2:])) > 1e-5

    def test_particle_number_and_symmetry(self):
        for name, dm in (("U", self.unrelaxed), ("D", self.full)):
            with self.subTest(density=name):
                assert np.isfinite(dm).all()
                check(dm, dm.T)
                check(dm.trace(), 4)
                check((dm - self.reference_dm).trace(), 0)

    def test_missing_normalization_fails(self):
        unnormalized = self.expected_d + self.norm * self.reference_dm
        assert np.max(abs(unnormalized - self.full)) > 1e-4
        with np.testing.assert_raises(AssertionError):
            check(self.full, unnormalized)

    def test_missing_second_order_singles_fails(self):
        with np.testing.assert_raises(AssertionError):
            check(self.unrelaxed, self.expected_d)

    def test_zero_gap_rejected(self):
        eps, g, nocc = model()
        eps[nocc] = eps[nocc - 1]
        with np.testing.assert_raises_regex(ValueError, "below"):
            densities(eps, g, nocc)

    def test_zero_interaction(self):
        eps, g, nocc = model()
        for dm in densities(eps, np.zeros_like(g), nocc):
            check(dm, self.reference_dm)
