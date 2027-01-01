"""Analytic, dense and Γ-screening checks for all physical Dyson roots."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_raises_regex
from pin import decks, reference
from roots import Dyson, Peak

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fixtures" / "gw"))
from gw import correlation, modes, poles
from test_gw import two_levels

sys.path.pop(0)

CASES = {name: args for name, *args in decks()}


def check_reference(spectrum, name):
    pin = reference(name, *CASES[name])
    expected = np.column_stack((pin["energies_Ha"], pin["weights"]))
    assert_allclose(spectrum.peaks, expected, rtol=0, atol=1e-10)
    assert_allclose(spectrum.moments, pin["moments"], rtol=0, atol=1e-10)
    ranked = sorted(pin["weights"], reverse=True)
    second = ranked[1] if len(ranked) > 1 else 0.0
    assert_allclose(
        [spectrum.strongest.weight, spectrum.runner_up.weight, spectrum.gap],
        [ranked[0], second, ranked[0] - second],
        rtol=0,
        atol=1e-10,
    )


def check_decision(result, reasons):
    assert result.selected == (None if reasons else result.strongest), "incorrect quasiparticle selection"
    assert result.reasons == reasons
    assert result.ambiguous == bool(reasons)


class TestReference(unittest.TestCase):
    def test_integer_energies_preserve_fractional_couplings(self):
        # For equal residues 3/4, F(x) = x(x² - 5/2)/(x² - 1).
        pin = reference("minority", 0, [-1, 1], [0.75, 0.75])
        assert_allclose(pin["energies_Ha"], [-np.sqrt(2.5), 0, np.sqrt(2.5)], rtol=0, atol=1e-10)
        assert_allclose(pin["weights"], [0.3, 0.4, 0.3], rtol=0, atol=1e-10)


class TestDyson(unittest.TestCase):
    def test_all_projected_eigenpairs(self):
        for name, args in CASES.items():
            with self.subTest(case=name):
                check_reference(Dyson(*args).solve(), name)

    def test_gamma_screening(self):
        eps, eri = two_levels()
        _, omega, xy = modes(eps, eri, 1)
        for p, vxc in enumerate((-0.54, -0.32)):
            e, w = poles(p, eps, eri, 1, omega, xy)
            h = eps[p] - eri[p, 0, 0, p] - vxc
            result = Dyson(h, e, w).solve()
            check_reference(result, f"gamma{p}")
            for x, z in result.peaks:
                sigma, derivative, _ = correlation(x, e, w)
                assert abs(x - h - sigma) <= 1e-9
                assert abs(z - 1 / (1 - derivative)) <= 1e-10
            assert result.selected == result.strongest

    def test_split_and_lead_threshold(self):
        for name, reasons in (
            ("split", ("no_majority", "small_lead")),
            ("below", ("small_lead",)),
            ("boundary", ("small_lead",)),
            ("above", ()),
            ("clear", ()),
            ("minority", ("no_majority",)),
        ):
            with self.subTest(case=name):
                check_decision(Dyson(*CASES[name]).solve(), reasons)

    def test_cubic(self):
        # tests/cpu/scf/internal/test_quasiparticle_root.cpp, SelectsTheStrongestOfThreeRoots.
        result = Dyson(*CASES["cubic"]).solve()
        assert_allclose(result.peaks, [(0, 0.12), (0.1, 0.07), (0.3, 0.81)], rtol=0, atol=1e-10)
        assert result.selected == result.peaks[2]
        assert result.runner_up == result.peaks[0]

    def test_inactive_and_empty(self):
        for args in (CASES["free"], (-0.375, [-0.375, 1], [0, 0])):
            result = Dyson(*args).solve()
            assert result.peaks == (Peak(-0.375, 1),)
            assert result.runner_up == Peak(None, 0)
            assert result.selected == result.peaks[0]
            assert result.gap == 1

    def test_duplicate_and_reordered(self):
        result = Dyson(0.25, [0.03, 0.12, 0.03, 0.3], [0.003, 0.0048, 0.0033, 0]).solve()
        check_reference(result, "cubic")

    def test_scaled_one_pole(self):
        result = Dyson(*CASES["scaled"]).solve()
        check_reference(result, "scaled")
        assert result.selected == result.peaks[1]

    def test_shifted_equal_split(self):
        # At resonance the roots are h ± sqrt(w), each with half the weight.
        for h, step in ((1, 2**-21), (-1, 2**-32), (1, 2**-52)):
            model = Dyson(h, [h], [step**2])
            x = [h - step, h + step]
            for method in ("solve", "assess"):
                with self.subTest(h=h, step=step, method=method):
                    result = model.solve() if method == "solve" else model.assess(x, [0.5, 0.5])
                    assert_allclose(result.peaks, [(x[0], 0.5), (x[1], 0.5)], rtol=0, atol=1e-10)
                    check_decision(result, ("no_majority", "small_lead"))

    def test_shifted_exterior_bounds(self):
        # At resonance both roots saturate the exterior bounds.
        for h in (-1, 1):
            with self.subTest(h=h):
                result = Dyson(h, [h], [0.75]).solve()
                step = np.sqrt(0.75)
                assert_allclose(result.peaks, [(h - step, 0.5), (h + step, 0.5)], rtol=0, atol=1e-10)
                check_decision(result, ("no_majority", "small_lead"))

    def test_asymmetric_rounding_at_resonance(self):
        # The exact offsets ±sqrt(w) round to unequal distances from 1 Ha.
        model = Dyson(1, [1], [2**-105])
        x = [1 - 2**-53, 1 + 2**-52]
        with self.subTest(method="solve"):
            result = model.solve()
            assert [peak.energy for peak in result.peaks] == x
            assert_allclose([peak.weight for peak in result.peaks], [0.5, 0.5], rtol=0, atol=1e-10)
            check_decision(result, ("no_majority", "small_lead"))
        for weights in (None, [1 / 3, 2 / 3]):
            with self.subTest(weights=weights), assert_raises_regex(ValueError, "derivative at refined root"):
                model.assess(x, weights)

    def test_shifted_interior_root(self):
        # For y=(x-1)/d, F(x)/d = (y+3)(y+1)(y-3)/((y+2)(y-1)).
        # Reflect the spectrum so the interior root is nearer each pole in turn.
        for d in (2**-36, -(2**-36)):
            with self.subTest(d=d):
                model = Dyson(1, [1 - 2 * d, 1 + d], [5 * d**2 / 3, 16 * d**2 / 3])
                expected = sorted([(1 - 3 * d, 1 / 3), (1 - d, 1 / 4), (1 + 3 * d, 5 / 12)])
                result = model.solve()
                assert_allclose(result.peaks, expected, rtol=0, atol=1e-10)
                check_decision(result, ("no_majority",))

    def test_tiny_split_rejects_displaced_peaks(self):
        model = Dyson(0, [0], [1e-22])
        reasons = ("no_majority", "small_lead")
        check_decision(model.assess([-1e-11, 1e-11]), reasons)
        # At the displaced energies the derivatives give 0.2 and 0.8, yet
        # both residuals and all three moment errors pass the absolute cutoffs.
        for weights in (None, [0.2, 0.8]):
            with self.subTest(weights=weights), assert_raises_regex(ValueError, "derivative"):
                model.assess([-5e-12, 2e-11], weights)

    def test_complex_object_array(self):
        model = Dyson(*CASES["split"])
        with assert_raises_regex(ValueError, "real"):
            model.assess(np.array([np.complex128(-1 + 5j), 1], dtype=object))
        check_decision(model.assess(np.array([-1, 1], dtype=object)), ("no_majority", "small_lead"))

    def test_distinct_close_poles_keep_weak_satellite(self):
        result = Dyson(0, [-1e-9, 1e-9], [0.75, 0.75]).solve()
        assert len(result.peaks) == 3
        x, z = result.peaks[1]
        assert x == 0
        assert_allclose(z, 1 / (1 + 1.5e18), rtol=1e-14, atol=0)

    def test_unresolvable_interval(self):
        with assert_raises_regex(ValueError, "interlace"):
            Dyson(0, [1, np.nextafter(1.0, 2.0)], [1, 1]).solve()

    def test_invalid_inputs(self):
        for args in (
            ([0], [1], [1]),
            (0, 1, 1),
            (0, [1], [[1]]),
            (0, [1], [-1]),
            (np.nan, [1], [1]),
            (0, [np.inf], [0]),
            (0, [1], [np.nan]),
            (0, [1j], [1]),
        ):
            with self.subTest(args=args), assert_raises_regex(ValueError, "scalar|negative|infs|NaNs|real"):
                Dyson(*args)

    def test_invalid_candidates(self):
        model = Dyson(*CASES["split"])
        for x, z, message in (
            ([-1, 0], [0.5, 0.5], "interlace"),
            ([-1, 1.1], [0.5, 0.5], "residual"),
            ([-1, 1], [0, 1], "positive"),
            ([-1, 1], [0.5, 0.49], "M0"),
            ([-1, 1], [0.51, 0.49], "M1"),
        ):
            with self.subTest(message=message), assert_raises_regex(ValueError, message):
                model.assess(x, z)

    def test_missing_satellite(self):
        with assert_raises_regex(ValueError, "one root per interval"):
            Dyson(*CASES["cubic"]).assess([0.0, 0.3], [0.12, 0.81])

    def test_second_moment_detects_redistribution(self):
        model = Dyson(*CASES["minority"])
        x = np.sqrt(2.5) * np.array([-1, 0, 1])
        result = model.assess(x, [0.3, 0.4, 0.3])
        assert result.reasons == ("no_majority",)
        with assert_raises_regex(ValueError, "M2 sum rule"):
            model.assess(x, [0.29, 0.42, 0.29])

    def test_derivative_detects_redistribution_preserving_three_moments(self):
        # F=(x²-1)(x²-9)/(x(x²-5)). The third difference annihilates quadratics.
        model = Dyson(0, [-np.sqrt(5), 0, np.sqrt(5)], [1.6, 1.8, 1.6])
        x = [-3, -1, 1, 3]
        model.assess(x, [0.25] * 4)
        with assert_raises_regex(ValueError, "Dyson derivative"):
            model.assess(x, [0.24, 0.28, 0.22, 0.26])

    def test_forced_winner_fails_on_split(self):
        result = Dyson(*CASES["split"]).solve()
        forced = replace(result, reasons=())
        with assert_raises_regex(AssertionError, "incorrect quasiparticle selection"):
            check_decision(forced, ("no_majority", "small_lead"))
