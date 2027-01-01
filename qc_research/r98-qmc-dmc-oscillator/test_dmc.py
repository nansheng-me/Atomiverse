"""Offline pins and independent-replica checks for the oscillator model."""

import unittest
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import hypot, sqrt
from unittest.mock import Mock, patch

import dmc
import numpy as np
from numpy.random import SeedSequence

# Reproduce in a separate interpreter with pin.py (no walkers).
GROUND = 0.5
PIN = {0.4: 0.5582575694955840, 0.08: 0.5103060268852506}
REPLICAS = 32


def estimate(samples):
    return float(samples.mean()), float(samples.std(ddof=1) / sqrt(samples.size))


def check_fine_energy(mean):
    assert abs(mean - GROUND) <= 0.025, f"fine energy {mean} outside ground-state tolerance"


class TestOscillator(unittest.TestCase):
    def test_local_energy(self):
        x = np.array([0.0, 1.0])
        np.testing.assert_allclose(dmc.Oscillator(0.4).local_energy(x), [0.25, 0.625], rtol=0, atol=1e-12)
        exact = dmc.Oscillator(0.4, a=1.0)
        np.testing.assert_allclose(exact.local_energy(x), 0.5, rtol=0, atol=1e-12)
        np.testing.assert_allclose(exact.run(4, SeedSequence(98), discard=0, steps=8), 0.5, rtol=0, atol=1e-12)

    def test_local_energy_integer_coordinates(self):
        # E_L(±12) = 1/4 + 3/8 × 144, where 144 exceeds the int8 range.
        model = dmc.Oscillator(0.08)
        for dtype in (np.int8, float):
            x = np.array([-12, 12], dtype=dtype)
            np.testing.assert_array_equal(model.local_energy(x), [54.25, 54.25])

    def test_unsigned_counts(self):
        exact = dmc.Oscillator(0.08, a=1.0)
        halves = exact.run(np.uint32(4), SeedSequence(98), discard=np.uint32(1), steps=np.uint32(4))
        assert halves == (GROUND, GROUND)

    def test_unsigned_time_step(self):
        seed = SeedSequence(98)
        expected = dmc.Oscillator(1).run(8, seed, discard=1, steps=4)
        assert dmc.Oscillator(np.uint32(1)).run(8, seed, discard=1, steps=4) == expected

    def test_selection(self):
        # Unshifted exponentials would both underflow. The second weight is twice the first.
        cdf = dmc._selection_cdf(np.array([-1000.0 - np.log(2), -1000.0]))
        np.testing.assert_allclose(cdf, [1 / 3, 1.0], rtol=0, atol=1e-12)
        for bad in (np.inf, -np.inf, np.nan):
            with np.testing.assert_raises_regex(ValueError, "finite log weights"):
                dmc._selection_cdf(np.array([0.0, bad]))

    def test_step(self):
        # First CDF breakpoint is 1/(1+2 exp(-0.6)), between 0.4 and 0.9.
        model = dmc.Oscillator(0.4)
        x = np.array([0.0, 2.0, 2.0])
        rng = Mock()
        rng.random.return_value = np.array([0.1, 0.4, 0.9])
        rng.standard_normal.return_value = np.array([1.0, -1.0, 0.0])
        offspring = model._step(x, model.local_energy(x), rng)
        np.testing.assert_allclose(offspring, [sqrt(0.4), -sqrt(0.4), 1.6], rtol=0, atol=1e-12)
        rng.random.assert_called_once_with(3)
        rng.standard_normal.assert_called_once_with(3)

    def test_measure_offspring_after_discard(self):
        model = dmc.Oscillator(0.4)
        populations = [np.array([9.0, 9.0]), np.array([0.0, 1.0]), np.array([-2.0, 0.0])]
        with patch.object(model, "_step", side_effect=populations):
            halves = model.run(2, SeedSequence(98), discard=1, steps=2)
        np.testing.assert_allclose(halves, [0.4375, 1.0], rtol=0, atol=1e-12)

    def test_reproducible(self):
        run = partial(dmc.Oscillator(0.08).run, 4, discard=2, steps=6)
        assert run(SeedSequence(98)) == run(SeedSequence(98))

    def test_bias_grid(self):
        cells = [(0.4, 4), (0.4, 512), (0.08, 4), (0.08, 512)]
        estimates = {}
        with ProcessPoolExecutor(max_workers=4) as pool:
            for (h, n), cell in zip(cells, SeedSequence(98).spawn(len(cells)), strict=True):
                run = partial(dmc.Oscillator(h).run, n, discard=round(8 / h), steps=round(48 / h))
                halves = np.array(list(pool.map(run, cell.spawn(REPLICAS))))
                mean, se = estimate(halves.mean(axis=1))
                drift, paired_se = estimate(halves[:, 1] - halves[:, 0])
                estimates[h, n] = mean, se
                print(
                    f"h={h} N={n} mean={mean:.8f} SE={se:.8f} time_bias={PIN[h] - GROUND:+.8f} "
                    f"population_residual={mean - PIN[h]:+.8f} total={mean - GROUND:+.8f} "
                    f"late-early={drift:+.8f} paired_SE={paired_se:.8f}"
                )
                assert abs(drift) <= 3 * paired_se, (h, n, drift, paired_se)
                if n == 512:
                    assert se <= 0.003, (h, se)
                    assert abs(mean - PIN[h]) <= 0.012, (h, mean)

        coarse, coarse_se = estimates[0.4, 512]
        fine, fine_se = estimates[0.08, 512]
        small, small_se = estimates[0.08, 4]
        check_fine_energy(fine)
        assert abs((coarse - fine) - (PIN[0.4] - PIN[0.08])) <= 0.015
        assert coarse - fine > 3 * hypot(coarse_se, fine_se)
        assert small - fine > 3 * hypot(small_se, fine_se)
        assert small - fine > 0.02

    def test_uniform_control(self):
        # Replace only the weights. Keep resampling, drift, diffusion and measurement.
        seeds = SeedSequence(98).spawn(5)[4].spawn(REPLICAS)
        model = dmc.Oscillator(0.08)
        with patch.object(dmc, "_selection_cdf", lambda logs: np.arange(1, logs.size + 1) / logs.size):
            halves = [model.run(512, seed, discard=100, steps=600) for seed in seeds]
        mean, se = estimate(np.mean(halves, axis=1))
        print(f"uniform h=0.08 N=512 mean={mean:.8f} SE={se:.8f}")
        # Euler drift alone has V = 1/(2a - a²h).
        assert abs(mean - 0.6326530612244898) <= 0.025
        with np.testing.assert_raises_regex(AssertionError, "outside ground-state tolerance"):
            check_fine_energy(mean)
