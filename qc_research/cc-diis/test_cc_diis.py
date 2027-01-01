"""Regression and unit checks for the CC amplitude mixer."""

import unittest
from itertools import permutations
from unittest.mock import patch

import numpy as np
from diis import CcAmplitudeDiis
from pin import ATOL, U, V, pins


def assert_amplitude(actual, expected):
    """Check all basis coefficients, including the zeros for evicted pairs."""
    assert actual.shape == np.shape(expected)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual.sum(), 1, atol=ATOL, rtol=0, equal_nan=False)
    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=0, equal_nan=False)


def drop_newest_control():
    """Send the finite, unit-sum prefix mixture through the same comparison."""
    rows = [row for row in pins() if row["case"] == "one_eviction"]
    assert_amplitude(np.array(rows[1]["amplitude"]), rows[2]["amplitude"])


class TestCcAmplitudeDiis(unittest.TestCase):
    def test_step_replays_exact_suffixes(self):
        for row in pins():
            with self.subTest(case=row["case"], step=row["step"]):
                if row["step"] == 0:
                    mixer = CcAmplitudeDiis(row["depth"])
                result = mixer.step(row["amp"], row["err"])
                assert mixer.size == len(row["retained"])
                if mixer.size == 1:
                    np.testing.assert_array_equal(result, row["amp"])
                assert_amplitude(result, row["amplitude"])

    def test_step_evicts_affinely_dependent_errors(self):
        # The midpoint contributes no new direction. The remaining weights
        # solve 7a + 11b = 0 and a + b = 1, so a = 11/4 and b = -7/4.
        for errors, size, expected in (
            ([[0.875, 0.875]] * 2, 1, [0, 1]),
            ([[x / 8, 0, 0] for x in (9, 7, 11)], 2, [0, 2.75, -1.75]),
        ):
            with self.subTest(errors=errors):
                mixer = CcAmplitudeDiis()
                for amp, err in zip(np.eye(len(errors)), errors, strict=True):
                    result = mixer.step(amp, err)
                assert mixer.size == size
                assert_amplitude(result, expected)

    def test_step_preserves_identical_amplitudes(self):
        # The weights 1/delta and 1 - 1/delta leave every component unchanged.
        error = np.ones(7)
        for delta in (2.0**-53, 2.0**-30):
            for value in (1.0, 0.1):
                with self.subTest(delta=delta, value=value):
                    amp = np.full(7, value)
                    mixer = CcAmplitudeDiis()
                    mixer.step(amp, (1 - delta) * error)
                    result = mixer.step(amp, error)
                    assert mixer.size == 2
                    np.testing.assert_array_equal(result, amp)

    def test_step_ignores_constant_residual_after_midpoint_eviction(self):
        # In either order, 1 + t²(1 - 2x)² has its unique minimum at x = 1/2.
        for t in (1e-10, 2.0**-54):
            for reverse in (False, True):
                with self.subTest(t=t, reverse=reverse):
                    mixer = CcAmplitudeDiis()
                    for amp, y in zip(np.eye(3), (0, -t, t), strict=True):
                        err = [y, 1, 0] if reverse else [1, y, 0]
                        result = mixer.step(amp, err)
                    assert mixer.size == 2
                    assert_amplitude(result, [0, 0.5, 0.5])

    def test_step_ignores_orthogonal_offset_after_midpoint_eviction(self):
        # Both rows vary, but the squared norm is 2 + 2t²(1 - 2x)² in either order.
        for t in (2.0**-20, 2.0**-32, 2.0**-52):
            for reverse in (False, True):
                with self.subTest(t=t, reverse=reverse):
                    mixer = CcAmplitudeDiis()
                    for amp, y in zip(np.eye(3), (0, -t, t), strict=True):
                        err = [1 + y, 1 - y, 0]
                        if reverse:
                            err[0], err[1] = err[1], err[0]
                        result = mixer.step(amp, err)
                    assert mixer.size == 2
                    assert_amplitude(result, [0, 0.5, 0.5])

    def test_step_ignores_orthogonal_offset_after_duplicate_eviction(self):
        # The last three deviations sum to zero and are orthogonal to the
        # common offset. Only equal weights cancel them after the first pair goes.
        deviations = np.array([[-1, -1, 2, 0], [2, -1, -1, 0], [-1, 2, -1, 0], [-1, -1, 2, 0]])
        for t in (2.0**-20, 2.0**-32, 2.0**-52):
            with self.subTest(t=t):
                mixer = CcAmplitudeDiis()
                for amp, err in zip(np.eye(4), [1, 1, 1, 0] + t * deviations, strict=True):
                    result = mixer.step(amp, err)
                assert mixer.size == 3
                assert_amplitude(result, [0, 1 / 3, 1 / 3, 1 / 3])

    def test_step_resolves_unequal_scales_after_duplicate_eviction(self):
        # Orthogonal v and w require equal weights on v ± w. To cancel
        # -a*v, those two weights together must be a times the last one.
        # In the second case, subtracting the newest error in float64
        # loses a bit of w even though every input is exactly representable.
        for scale, split in ((2.0**-32, 2.0**-52), (2, 2.0**-32 + 2.0**-51)):
            v = scale * np.array([1, -1, 0, 0])
            w = split * np.array([1, 1, -2, 0])
            for offset in (0, 1):
                for a in (2, 1):
                    with self.subTest(scale=scale, split=split, offset=offset, a=a):
                        errors = offset * np.array([1, 1, 1, 0]) + np.array([-a * v, v + w, v - w, -a * v])
                        mixer = CcAmplitudeDiis()
                        for amp, err in zip(np.eye(4), errors, strict=True):
                            result = mixer.step(amp, err)
                        assert mixer.size == 3
                        assert_amplitude(result, np.array([0, a, a, 2]) / (2 * (a + 1)))

    def test_step_preserves_the_mixture_for_each_anchor_after_duplicate_eviction(self):
        basis = np.eye(4)
        # The first coordinate fixes w_a + w_c = 1/3, while the second
        # requires w_a - w_c = 1/t. Only the sum enters the amplitude.
        t = 2.0**-52
        opposing = ([-2 * t, 1 - t, 0, 0], [-2 * t, 1 + t, 0, 0], [t, 1, 0, 0])
        # e0 + e1 + 2 e2 = 0 holds even when the smallest error anchors the solve.
        s = 2.0**-44
        parallel = ([1, 1, 0, 0], [-1 - s, -1 + s, 0, 0], [s / 2, -s / 2, 0, 0])
        for errors, amps, expected in (
            (opposing, basis[[0, 0, 1]], [1 / 3, 2 / 3, 0, 0]),
            (parallel, basis, [0.25, 0.25, 0.5, 0]),
        ):
            for order in permutations(range(3)):
                with self.subTest(errors=errors, order=order):
                    mixer = CcAmplitudeDiis()
                    for i in (*order, order[0]):
                        result = mixer.step(amps[i], errors[i])
                    assert mixer.size == 3
                    assert_amplitude(result, expected)

    def test_drop_newest_fails_on_components(self):
        with np.testing.assert_raises_regex(AssertionError, "Mismatched elements: 2 / 3"):
            drop_newest_control()

    def test_step_wraps_before_eviction_and_reuses_slots(self):
        # Orthogonal unit errors have equal weights. After the first wrap,
        # [2, 3, 2] loses the older 2, then a new direction restores depth 3.
        basis = np.eye(6)
        mixer = CcAmplitudeDiis(3)
        directions = (0, 1, 2, 3, 2, 4)
        suffixes = ((0,), (0, 1), (0, 1, 2), (1, 2, 3), (3, 4), (3, 4, 5))
        for i, (direction, retained) in enumerate(zip(directions, suffixes, strict=True)):
            result = mixer.step(basis[i], basis[direction])
            assert mixer.size == len(retained)
            assert_amplitude(result, basis[list(retained)].mean(axis=0))

    def test_step_owns_both_snapshots(self):
        mixer = CcAmplitudeDiis()
        amp = np.array(U, dtype=float)
        err = amp.copy()
        result = mixer.step(amp, err)
        amp[:] = err[:] = result[:] = 0
        assert_amplitude(mixer.step([0, 1, 0], V), [0.8, 0.2, 0])

    def test_step_rejects_bad_input_before_insertion(self):
        mixer = CcAmplitudeDiis(2)
        mixer.step(U, U)
        for amp, err in (
            (U, [1]),
            ([1], [1]),
            ([U], [V]),
            ([1j, 0, 0], V),
            (U, ["1", "0", "0"]),
            ([np.nan, 0, 0], V),
            (U, [0, np.inf, 0]),
        ):
            with np.testing.assert_raises(ValueError):
                mixer.step(amp, err)
            assert mixer.size == 1
        assert_amplitude(mixer.step([0, 1, 0], V), [0.8, 0.2, 0])

    def test_constructor_requires_positive_integer_depth(self):
        for depth in (0, -1, True, 1.5):
            with np.testing.assert_raises(ValueError):
                CcAmplitudeDiis(depth)

    def test_step_depth_one_keeps_latest(self):
        mixer = CcAmplitudeDiis(1)
        mixer.step(U, U)
        np.testing.assert_array_equal(mixer.step(V, V), V)
        assert mixer.size == 1

    def test_step_retries_nonfinite_coefficients(self):
        mixer = CcAmplitudeDiis()
        mixer.step(U, U)
        with patch("numpy.linalg.lstsq", return_value=(np.array([np.inf]), None, 1, None)):
            result = mixer.step(V, V)
        assert mixer.size == 1
        np.testing.assert_array_equal(result, V)

    def test_step_discards_overflowing_mixture(self):
        # Errors u and 2u give weights 2 and -1. The first product overflows.
        mixer = CcAmplitudeDiis()
        mixer.step([np.finfo(float).max, 0, 0], U)
        result = mixer.step(V, [2, 0, 0])
        assert mixer.size == 1
        np.testing.assert_array_equal(result, V)
