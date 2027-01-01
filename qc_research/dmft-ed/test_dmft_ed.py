"""Check the CPU Lehmann sum against single-spin Anderson impurity limits."""

import unittest
from functools import partial

import numpy as np
from fixtures.dmft.dmft import anderson_ed
from pin import ATOM, BETA, ED_ATOL, FREE, IW, SPECTATOR, Case, reference

compare = partial(np.testing.assert_allclose, atol=ED_ATOL, rtol=0, equal_nan=False)


class TestAndersonED(unittest.TestCase):
    @staticmethod
    def check_limit(case):
        expected = reference(case, IW)
        actual = anderson_ed(IW, BETA, case.u, case.bath, case.hopping)
        np.testing.assert_equal(actual.shape, IW.shape)
        np.asarray_chkfinite(actual)
        compare(actual, expected)
        print(f"{case.name} max |G_ED - G_ref| = {np.max(np.abs(actual - expected)):.6g} eV^-1")

    def test_atomic_limit(self):
        self.check_limit(ATOM)

    def test_disconnected_bath_cancels(self):
        self.check_limit(SPECTATOR)

    def test_reference_rejects_truncated_hopping(self):
        truncated = Case("truncated", 2.0, (-0.5, 0.5), (0.0,))
        with np.testing.assert_raises(ValueError):
            reference(truncated, IW)

    def test_free_limit(self):
        self.check_limit(FREE)

    def test_reject_reflected_bath(self):
        expected = reference(FREE, IW)
        reflected = anderson_ed(IW, BETA, FREE.u, -np.array(FREE.bath), FREE.hopping)
        np.testing.assert_equal(reflected.shape, IW.shape)
        np.asarray_chkfinite(reflected)
        # Reflection preserves the imaginary part. An imaginary-only check would miss this error.
        compare(reflected, -expected.conj())
        mismatch = abs(reflected[0] - expected[0])
        np.testing.assert_array_less(1e-3, mismatch)
        with np.testing.assert_raises(AssertionError):
            compare(reflected, expected)
        print(f"reflected bath rejected at n=0 with |G_ED - G_ref| = {mismatch:.6g} eV^-1")
