"""Check the complex layout and Fourier convention against direct signed sums."""

import unittest
from math import prod

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_raises
from pin import COEFFICIENTS, DIMS, MODES, SLOTS, reference
from pw_fft import WaveFFT
from scipy import fft

N = prod(DIMS)
ATOL = 1e-12
CONTROL_MIN = 1e-6


def check_samples(actual, expected):
    assert np.isfinite(actual).all()
    assert_allclose(actual, expected, atol=ATOL, rtol=0, strict=True)


class TestWaveFFT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = WaveFFT(DIMS, MODES)
        cls.pin = reference()
        cls.grid = np.zeros((2, N), dtype=np.complex128)
        cls.grid[:, SLOTS] = COEFFICIENTS

    def test_scatter_including_unoccupied_slots(self):
        assert_array_equal(self.plan.scatter(COEFFICIENTS), self.grid, strict=True)

    def test_scatter_large_unsigned_mode(self):
        modes = np.array([[0, 2**64 - 1, 0]], dtype=np.uint64)
        expected = np.zeros((1, N), dtype=np.complex128)
        expected[0, 12] = 1j  # (2**64 - 1) mod 6 = 3
        assert_array_equal(WaveFFT(DIMS, modes).scatter([[1j]]), expected, strict=True)

    def test_scatter_integer_triplets_before_dtype_promotion(self):
        expected = np.zeros((1, 42), dtype=np.complex128)
        expected[0, 1] = 1j  # 2**3 = 1 (mod 7), so 2**64 - 1 = 1 (mod 7).
        for h in (1, np.uint64(1), 2**64 - 1, 2**96):
            with self.subTest(h=h):
                plan = WaveFFT((7, 2, 3), [(h, 0, 0)])
                assert_array_equal(plan.scatter([[1j]]), expected, strict=True)

    def test_synthesize_signed_modes(self):
        check_samples(self.plan.synthesize(COEFFICIENTS), self.pin["waves"])

    def test_project_off_origin_impulse(self):
        check_samples(self.plan.project(self.pin["impulse"]), self.pin["projection"])

    def test_local_potential_mixes_modes(self):
        waves = self.plan.synthesize(COEFFICIENTS)
        check_samples(self.plan.project(self.pin["potential"] * waves), self.pin["weighted"])

    def test_recovery(self):
        check_samples(self.plan.project(self.plan.synthesize(COEFFICIENTS)), COEFFICIENTS)

    def test_parseval_per_band(self):
        waves = self.plan.synthesize(COEFFICIENTS)
        check_samples(np.mean(abs(waves) ** 2, axis=1), np.sum(abs(COEFFICIENTS) ** 2, axis=1))

    def test_mode_permutation(self):
        order = [3, 0, 5, 1, 2, 4]
        plan = WaveFFT(DIMS, np.asarray(MODES)[order])
        check_samples(plan.synthesize(COEFFICIENTS[:, order]), self.pin["waves"])
        check_samples(plan.project(self.pin["impulse"]), self.pin["projection"][:, order])

    def test_band_isolation(self):
        c = COEFFICIENTS.copy()
        c[0] = 0
        waves = self.plan.synthesize(c)
        assert_array_equal(waves[0], 0)
        check_samples(waves[1], self.pin["waves"][1])
        check_samples(self.plan.project(waves), c)

    def test_reject_wrapped_aliases(self):
        with assert_raises(ValueError):
            WaveFFT(DIMS, [(-1, 2, -3), (3, 2, 5)])
        with assert_raises(ValueError):
            WaveFFT((7, 2, 3), [(2**64 - 1, 0, 0), (1, 0, 0)])

    def test_reject_invalid_dimensions(self):
        for dims in [(4, 6), (4, 0, 8), (-4, 6, 8), (4.0, 6, 8), (True, 6, 8), (np.timedelta64(4, "ns"), 6, 8)]:
            with self.subTest(dims=dims), assert_raises(ValueError):
                WaveFFT(dims, MODES)

    def test_reject_invalid_modes(self):
        for modes in [
            [1, 2, 3],
            [(1, 2)],
            [(1, 2, 0.5)],
            [(np.uint64(1), 0, 0.0)],
            [(np.timedelta64(1, "ns"), 0, 0)],
            [(True, 0, 0)],
        ]:
            with self.subTest(modes=modes), assert_raises(ValueError):
                WaveFFT(DIMS, modes)

    def test_reject_mismatched_panels(self):
        with assert_raises(ValueError):
            self.plan.scatter(COEFFICIENTS[0])
        with assert_raises(ValueError):
            self.plan.synthesize(COEFFICIENTS[:, :-1])
        with assert_raises(ValueError):
            self.plan.project(self.pin["waves"].T)
        with assert_raises(ValueError):
            self.plan.project(self.pin["impulse"][0])

    def test_control_z_fastest_scatter(self):
        wrong = WaveFFT(DIMS[::-1], np.asarray(MODES)[:, ::-1]).scatter(COEFFICIENTS)
        assert np.max(abs(wrong - self.grid)) > CONTROL_MIN
        with assert_raises(AssertionError):
            assert_array_equal(wrong, self.grid, strict=True)

    def test_control_unnormalized_gather(self):
        raw = fft.fftn(self.pin["impulse"].reshape(1, *DIMS[::-1]), axes=(1, 2, 3))
        wrong = raw.reshape(1, N)[:, SLOTS]
        expected = self.pin["projection"]
        assert np.max(abs(wrong - expected)) > CONTROL_MIN
        with assert_raises(AssertionError):
            check_samples(wrong, expected)
