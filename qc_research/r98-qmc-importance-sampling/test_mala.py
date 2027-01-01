"""Deterministic transition checks and an independent-walker radial regression."""

import unittest
from math import hypot, log, pi, sqrt

import numpy as np
from mala import HydrogenMALA
from numpy.random import PCG64, Generator, SeedSequence
from numpy.testing import assert_allclose, assert_array_equal, assert_raises
from pin import reference

ATOL = 2e-13
PIN = reference()


def check_balance(pair, forward, reverse):
    """Compare accepted log fluxes using only the pin for both proposal densities."""
    xy = -2 * hypot(*pair["x"]) - log(pi) + pair["log_forward"] + min(0, forward)
    yx = -2 * hypot(*pair["y"]) - log(pi) + pair["log_reverse"] + min(0, reverse)
    assert_allclose(xy, yx, atol=ATOL, rtol=0)
    return abs(xy - yx)


def transition_ratios(pair):
    """Drive both directions with U just below the independently pinned cutoff."""
    h = PIN["h"]
    ratios = []
    for start, end in (("x", "y"), ("y", "x")):
        chain = HydrogenMALA([pair[start]], h)
        mean = np.array([pair["mean_" + start]])
        target = np.array([pair[end]])
        expected = pair["log_ratio"] if start == "x" else -pair["log_ratio"]
        cutoff = np.exp(min(0, expected))
        accepted, ratio = chain.step((target - mean) / sqrt(h), [cutoff - 1e-10])
        assert accepted[0]
        assert_allclose(chain.positions, target, atol=ATOL, rtol=0)
        ratios.append(ratio[0])
    return ratios


class TestHydrogenMALA(unittest.TestCase):
    def test_invalid_parameters(self):
        for value in (0, -1, np.nan, np.inf, -np.inf):
            with assert_raises(ValueError):
                HydrogenMALA([[0, 0, 0]], value)
            with assert_raises(ValueError):
                HydrogenMALA([[0, 0, 0]], 0.5, delta=value)

    def test_proposal_parameters_are_snapshots(self):
        h, delta = np.array(0.25), np.array(0.125)
        chain = HydrogenMALA([[1, 0, 0]], h, delta)
        h[...] = 1
        delta[...] = 2
        accepted, ratio = chain.step([[1, 0, 0]], [0.5])
        # Both drifts are -1 along x, so the Gaussian terms cancel the density change.
        assert_array_equal(accepted, [True])
        assert_array_equal(chain.positions, [[1.25, 0, 0]])
        assert_array_equal(chain.drift, [[-1, 0, 0]])
        assert_array_equal(ratio, [0])

    def test_invalid_inputs_do_not_move_walkers(self):
        for positions in ([], [[1, 2]], [[np.inf, 0, 1]]):
            with assert_raises(ValueError):
                HydrogenMALA(positions, 0.5)
        chain = HydrogenMALA([[1, 0, 0]], 0.5)
        for normal, uniform in (([0, 0, 0], [0]), ([[0, 0, np.nan]], [0]), ([[0, 0, 0]], [1])):
            with assert_raises(ValueError):
                chain.step(normal, uniform)
        assert_array_equal(chain.positions, [[1, 0, 0]])

    def test_drift_at_and_around_cusp(self):
        with np.errstate(all="raise"):
            for delta, tiny_destination in ((PIN["delta"], 3e-300), (0.25, 1e-300)):
                below, above = np.nextafter(delta, [0, 1])
                radii = np.array([0, 1e-300, below, delta, above, 2])
                x = np.zeros((len(radii), 3))
                x[:, 0] = radii
                chain = HydrogenMALA(x, 0.5, delta)
                assert_array_equal(chain.radii, radii)
                b = chain.drift
                assert np.isfinite(b).all()
                assert_array_equal(b[:, 0], [0, -1e-300 / delta, -below / delta, -1, -1, -1])
                assert_array_equal(b[:, 1:], 0)
                assert_allclose(b[2:5, 0], -1, atol=2e-15, rtol=0)
                assert (np.hypot.reduce(b, axis=1) <= 1 + 2e-15).all()
                accepted, ratios = chain.step(np.zeros_like(x), np.zeros(len(x)))
                assert accepted.all() and np.isfinite(ratios).all()
                assert ratios[0] == 0
                assert chain.radii[1] == tiny_destination
                assert ratios[1] == -2 * (tiny_destination - 1e-300)
            assert_allclose(HydrogenMALA([[2, -3, 6]], 0.5).drift, [[-2 / 7, 3 / 7, -6 / 7]], atol=2e-15, rtol=0)

    def test_subnormal_drift(self):
        tiny = np.finfo(np.float64).smallest_subnormal
        x = [[tiny, tiny, 0], [0, 0, 0], [0, 0, 1]]
        with np.errstate(all="raise"):
            for delta, component in ((tiny, -1 / sqrt(2)), (2 * tiny, -0.5)):
                chain = HydrogenMALA(x, 0.5, delta)
                assert_array_equal(chain.radii, [tiny, 0, 1])
                assert_allclose(chain.drift, [[component, component, 0], [0, 0, 0], [0, 0, -1]], atol=2e-15, rtol=0)
                assert (np.hypot.reduce(chain.drift, axis=1) <= 1 + 2e-15).all()

    def test_proposal_means_and_noise_scale(self):
        for key in ("x", "y"):
            chain = HydrogenMALA([p[key] for p in PIN["pairs"]], PIN["h"])
            chain.step(np.zeros((3, 3)), np.zeros(3))
            assert_allclose(chain.positions, [p["mean_" + key] for p in PIN["pairs"]], atol=ATOL, rtol=0)
        for h in (0.25, 0.5):
            chain = HydrogenMALA([[1, 0, 0]], h)
            chain.step([[1, -1, 2]], [0])
            assert_allclose(chain.positions, [[1 - h + sqrt(h), -sqrt(h), 2 * sqrt(h)]], atol=ATOL, rtol=0)

    def test_ratios_and_detailed_balance(self):
        for pair in PIN["pairs"]:
            forward, reverse = transition_ratios(pair)
            assert_allclose([forward, reverse], [pair["log_ratio"], -pair["log_ratio"]], atol=ATOL, rtol=0)
            check_balance(pair, forward, reverse)

    def test_density_only_rule_breaks_balance(self):
        pair = PIN["pairs"][0]
        density_only = -2 * (hypot(*pair["y"]) - hypot(*pair["x"]))
        with assert_raises(AssertionError):
            check_balance(pair, density_only, -density_only)
        # With the target terms canceled the mismatch is exactly the proposal asymmetry.
        assert_allclose(abs(pair["log_forward"] - pair["log_reverse"]), 1, atol=ATOL, rtol=0)
        assert density_only < log(0.25) < pair["log_ratio"]

    def test_acceptance_and_rejection_update_all_fields_together(self):
        pair = PIN["pairs"][0]
        chain = HydrogenMALA([pair["x"]] * 2, PIN["h"])
        noise = (np.array(pair["y"]) - pair["mean_x"]) / sqrt(PIN["h"])
        accepted, _ = chain.step(np.stack([noise, noise]), [0.25, 0.5])
        assert_array_equal(accepted, [True, False])
        assert_array_equal(chain.positions[1], pair["x"])
        assert_allclose(chain.positions[0], pair["y"], atol=ATOL, rtol=0)
        assert_allclose(chain.radii, [1.5, 0.5], atol=ATOL, rtol=0)
        assert_array_equal(chain.drift, [[0, -1, 0], [-1, 0, 0]])


def radial_statistics(h, seed):
    """Summarize radius and the unit-ball indicator, keeping time correlations within walkers."""
    walkers, steps = 256, 512
    rng = Generator(PCG64(seed))
    radii = rng.gamma(3, 0.5, walkers)
    directions = rng.standard_normal((walkers, 3))
    initial = directions * (radii / np.linalg.norm(directions, axis=1))[:, None]
    chain = HydrogenMALA(initial, h)
    totals = np.zeros((2, walkers))
    accepted = 0
    for _ in range(steps):
        mask, _ = chain.step(rng.standard_normal(initial.shape), rng.random(walkers))
        accepted += np.count_nonzero(mask)
        r = chain.radii
        totals[0] += r
        totals[1] += r <= 1
    assert 0 < accepted < walkers * steps
    averages = totals / steps
    return averages.mean(axis=1), averages.std(axis=1, ddof=1) / sqrt(walkers), accepted


class TestStationarity(unittest.TestCase):
    def test_radial_law_at_both_variances(self):
        target = np.array([PIN["mean_r"], PIN["cdf_1"]])
        results = []
        for h, seed in zip((0.25, 0.5), SeedSequence(98).spawn(2), strict=True):
            estimate, se, _ = radial_statistics(h, seed)
            assert np.isfinite(se).all() and (se > 0).all()
            error = abs(estimate - target)
            assert (error <= 5 * se).all(), (h, estimate, se)
            assert (error <= [0.05, 0.03]).all(), (h, estimate)
            results.append((estimate, se))
        (a, sa), (b, sb) = results
        assert (abs(a - b) <= 5 * np.hypot(sa, sb)).all(), results
