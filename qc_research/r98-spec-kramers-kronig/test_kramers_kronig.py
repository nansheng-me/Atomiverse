"""Check the static sum, its separate errors and the missing-tail control."""

import math
import unittest
from itertools import pairwise

import numpy as np
from kramers_kronig import Lorentz
from pin import STATIC, spectral_pin

MODEL = Lorentz(3.0, 2.0, 1.0)
COUNTS = (128, 256, 512, 1024)


def assert_static(value):
    np.testing.assert_array_less(abs(value - STATIC), 5e-9)


class TestLorentz(unittest.TestCase):
    def test_passive_spectrum_and_zero_limit(self):
        w = np.linspace(0.0, 12.0, 1025)
        loss_ratio = MODEL.loss_over_frequency(w)
        np.testing.assert_allclose(loss_ratio[0], 3 / 16, rtol=0, atol=1e-15)
        absorption = w[1:] * loss_ratio[1:]
        assert np.all(absorption > 0)
        np.testing.assert_allclose(MODEL.loss_over_frequency(np.array([2.0])), [0.75], rtol=0, atol=1e-15)

    def test_integer_grid_preserves_passivity(self):
        model = Lorentz(3, 2, 1)
        for dtype in (np.int16, np.float64):
            with self.subTest(dtype=dtype):
                ratio = model.loss_over_frequency(np.array([16], dtype=dtype))
                np.testing.assert_allclose(ratio, [3 / 63760], rtol=0, atol=1e-19)

    def test_far_from_resonance_preserves_representable_loss(self):
        f, omega, gamma, w = 3.0, 2e-120, 1e-120, 1e-30
        chi = f / (omega**2 - w**2 - 1j * gamma * w)
        ratio = Lorentz(f, omega, gamma).loss_over_frequency(np.array([w]))
        np.testing.assert_allclose(ratio, [chi.imag / w], rtol=0, atol=2e-15)

    def test_frequency_rescaling_preserves_band_and_tail(self):
        reference, tail = MODEL.reconstruct(6, (2048,))
        for scale in (1e80, 1e-80):
            with self.subTest(scale=scale), np.errstate(over="raise", divide="raise", invalid="raise"):
                model = Lorentz(3 * scale**2, 2 * scale, scale)
                ratio = model.loss_over_frequency(np.array([0.0, 2 * scale]))
                np.testing.assert_allclose(scale * ratio, [3 / 16, 0.75], rtol=0, atol=1e-15)
                bands, scaled_tail = model.reconstruct(6 * scale, (2048,))
                np.testing.assert_allclose([bands[2048], scaled_tail], [reference[2048], tail], rtol=0, atol=1e-15)
                assert_static(bands[2048] + scaled_tail)

    def test_underdamped_domain(self):
        for params in ((0, 2, 1), (3, -2, 1), (3, 2, 0), (3, 2, 4), (3, 2, 5), (math.inf, 2, 1), (3, math.nan, 1)):
            with self.subTest(params=params), np.testing.assert_raises(ValueError):
                Lorentz(*params)

    def test_grid_domain(self):
        for cutoff, counts in ((2, COUNTS), (math.inf, COUNTS), (6, ()), (6, (0,)), (6, (1.5,)), (6, (3, 8))):
            with self.subTest(cutoff=cutoff, counts=counts), np.testing.assert_raises(ValueError):
                MODEL.reconstruct(cutoff, counts)

    def test_float32_cutoff_near_resonance(self):
        cutoff = np.float32(2.0)
        counts = (65536,)
        model = Lorentz(3.0, 1.99999999, 1.0)
        bands, tail = model.reconstruct(cutoff, counts)
        assert (bands, tail) == model.reconstruct(2.0, counts)
        np.testing.assert_allclose(bands[65536] + tail, 3.0 / model.omega**2, rtol=0, atol=5e-9)
        for omega in (2.0, 2.00000001):
            with self.subTest(omega=omega), np.testing.assert_raises(ValueError):
                Lorentz(3.0, omega, 1.0).reconstruct(cutoff, counts)

    def test_band_converges_quadratically(self):
        reference, exact_tail = spectral_pin(6)
        counts = (*COUNTS, 2048)
        params = (3.0, 2.0, 1.0)
        cases = (
            (params, 6),
            (params, 6.0),
            (params, np.float32(6)),
            ((np.float32(3), 2.0, 1.0), 6.0),
            ((3.0, np.float32(2), 1.0), 6.0),
            ((3.0, 2.0, np.float32(1)), 6.0),
        )
        for inputs, cutoff in cases:
            with self.subTest(inputs=inputs, cutoff=cutoff):
                bands, tail = Lorentz(*inputs).reconstruct(cutoff, counts)
                tail = float(tail)
                errors = [abs(float(bands[n]) - reference) for n in counts]
                for coarse, fine in pairwise(errors):
                    assert 3.8 < coarse / fine < 4.2, errors
                assert_static(float(bands[1024]) + tail)
                np.testing.assert_allclose(tail, exact_tail, rtol=0, atol=1e-12)

    def test_cutoff_at_equal_spacing(self):
        short, tail6 = MODEL.reconstruct(6, (512,))
        long, tail12 = MODEL.reconstruct(12, (1024,))
        for cutoff, tail in ((6, tail6), (12, tail12)):
            _, reference = spectral_pin(cutoff)
            np.testing.assert_allclose(tail, reference, rtol=0, atol=1e-12)
        assert 0 < tail12 < tail6
        assert 0 < STATIC - long[1024] < STATIC - short[512]
        assert abs(long[1024] + tail12 - STATIC) < 1e-9

    def test_omitting_only_tail_fails_static_check(self):
        bands, tail = MODEL.reconstruct(6, (1024,))
        band = bands[1024]
        assert_static(band + tail)
        assert STATIC - band > 3e-3
        with np.testing.assert_raises(AssertionError):
            assert_static(band)
