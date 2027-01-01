"""Regression against the full spin space and its longitudinal sum rules."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_less, assert_equal, assert_raises
from spectral_moment import solve

ATOL = 1e-11

# Independent pin.py output, Python 3.12.3 / NumPy 2.6.0, N=8, J2/J1=0.30.
# Columns are ||Fq g||² and the half double commutator. At m=0, F0 g=0.
GROUND_ENERGY = -3.213724921397928
FULL = np.array(
    [
        [0.0, 0.0],
        [0.06800382839070113, 0.055329833106845014],
        [0.17808585209348501, 0.23512790648508142],
        [0.35794110987957845, 0.48029098712614277],
        [0.7919384192724696, 0.6009858274958126],
        [0.3579411098795785, 0.48029098712614277],
        [0.178085852093485, 0.2351279064850814],
        [0.06800382839070114, 0.055329833106845],
    ]
)
# Quadratic forms on full-space projections above 1.5 J1, m=3 and m=4.
DISCARDED = np.array(
    [
        [0.060835883909967955, 0.12595209319844006],
        [0.15151360304413478, 0.31178857361200873],
    ]
)


class SpectralMomentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = solve()

    def test_ground_and_full_moments(self):
        assert_allclose(self.result.ground_energy, GROUND_ENERGY, atol=ATOL, rtol=0)
        assert_allclose(self.result.full, FULL, atol=ATOL, rtol=0)

    def test_inversion_and_sum_rules(self):
        for band in (self.result.full, self.result.retained, self.result.discarded):
            assert_equal(band.shape, (8, 2))
            assert_equal(np.isfinite(band), True)
            assert_equal(band >= 0, True)
            assert_allclose(band, band[-np.arange(8)], atol=ATOL, rtol=0)
        assert_allclose(self.result.full[0, 1], 0, atol=ATOL, rtol=0)
        assert_allclose(self.result.full[:, 0].sum(), 8 / 4, atol=ATOL, rtol=0)

    def test_cutoff_losses_and_closure(self):
        _, full, retained, discarded = self.result
        assert_allclose(retained + discarded, full, atol=ATOL, rtol=0)
        assert_allclose(discarded[3:5], DISCARDED, atol=ATOL, rtol=0)
        assert_array_less(0, retained[3:5, 0])
        assert_array_less(0.1, discarded[3:5, 1])

    def test_truncated_spectrum_fails_full_sum_rule(self):
        with assert_raises(AssertionError):
            assert_allclose(self.result.retained[3, 1], FULL[3, 1], atol=ATOL, rtol=0)
