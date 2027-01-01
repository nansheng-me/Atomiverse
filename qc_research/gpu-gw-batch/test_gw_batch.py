"""CPU simulation checks for frequency-first GW screening."""

import unittest
from decimal import FloatOperation, Inexact, localcontext

import numpy as np
from gw_batch import screen
from pin_gw_batch import decks, scalar_screen


class TestScreen(unittest.TestCase):
    def test_two_levels(self):
        # fixtures/gw/test_gw.py, two_levels: gap 1 Ha, (01|01) = 5/16 Ha.
        _, energies, factors, grid = next(decks())
        grid = np.append(grid, 1e9)
        expected = -1.25 / (grid**2 + 2.25)
        actual = screen(energies, factors, grid, 3)
        np.testing.assert_allclose(actual, expected[:, None, None], rtol=0, atol=2e-15, equal_nan=False)
        # Subtracting I after inversion would lose this entire tail.
        assert actual[-1, 0, 0] < 0

    def test_small_gap_rank_one(self):
        # At u=0 the vector (1, 1) has polarization eigenvalue -8/gap.
        gap = 1e-15
        actual = screen([0, gap], np.ones((2, 1, 1)), [0], 1)
        expected = np.full((1, 2, 2), -4 / (8 + gap))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15, equal_nan=False)
        np.testing.assert_array_equal(actual, actual.swapaxes(-1, -2))

    def test_repeated_transitions_preserve_weak_mode(self):
        # At u=0 the (1,1) and (1,-1) modes have Pi eigenvalues -16/gap and -8.
        factors = np.array([[[1, 1, 1]], [[-1, 1, 1]]])
        for gap in (1e-15, 1e-32):
            strong = -16 / (16 + gap)
            weak = -8 / 9
            diagonal = (strong + weak) / 2
            off_diagonal = (strong - weak) / 2
            expected = [[diagonal, off_diagonal], [off_diagonal, diagonal]]
            for order in (1, -1):
                with self.subTest(gap=gap, order=order):
                    virtual = [1, gap, gap]
                    inputs = ([0, *virtual[::order]], factors[:, :, ::order], [1, 0, 0])
                    reference = scalar_screen(*inputs)
                    actual = screen(*inputs, 2)
                    for stack in (actual, reference):
                        np.testing.assert_allclose(stack[1], expected, rtol=0, atol=2e-15, equal_nan=False)
                        np.testing.assert_array_equal(stack[1], stack[2])
                    np.testing.assert_allclose(actual, reference, rtol=0, atol=2e-15, equal_nan=False)

    def test_interleaved_screening_strengths(self):
        # One column x gives S = -4 d x x^T / (u^2 + d^2 + 4 d x^T x).
        gap = 0.01
        x = np.array([1, 2])
        grid = np.array([1.0, 0.1, 0.0, 0.1, 0.0, 1.0, 0.0])
        inputs = ([0, gap], x[:, None, None], grid)
        expected = -4 * gap * np.outer(x, x) / (grid[:, None, None] ** 2 + gap**2 + 4 * gap * (x @ x))
        for actual in (screen(*inputs, 3), scalar_screen(*inputs)):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15, equal_nan=False)
            np.testing.assert_array_equal(actual, actual.swapaxes(-1, -2))

    def test_scalar_identical_transitions(self):
        # Each transition contributes -4/gap to the static polarization.
        gap = 1e-15
        actual = scalar_screen([0, gap, gap], [[[1, 1]]], [0])
        np.testing.assert_allclose(actual, [[[-8 / (8 + gap)]]], rtol=0, atol=2e-15, equal_nan=False)

    def test_integer_inputs(self):
        # Unit gap and coupling at u=2 give Pi=-4/5 and S=-4/9.
        inputs = ([0, 1], np.ones((1, 1, 1), dtype=int), [2])
        for actual in (screen(*inputs, np.uint64(1)), scalar_screen(*inputs)):
            np.testing.assert_allclose(actual, [[[-4 / 9]]], rtol=0, atol=2e-15, equal_nan=False)

    def test_integer_factors_preserve_antisymmetric_mode(self):
        # L (1,-1) = (1,-1). At unit gaps and u=0, Pi has eigenvalue -4.
        a = 2**53
        factors = [[[a + 1, a]], [[a, a + 1]]]
        for coefficients in (factors, np.array(factors, dtype=np.uint64), [[[a + 1, float(a)]], [[a, a + 1]]]):
            inputs = ([0, 1, 1], coefficients, [0])
            for name, result in (("batch", screen(*inputs, 1)), ("scalar", scalar_screen(*inputs))):
                with self.subTest(method=name, factors=coefficients):
                    mode = result[0] @ [1, -1]
                    np.testing.assert_allclose(mode, [-4 / 5, 4 / 5], rtol=0, atol=2e-15, equal_nan=False)

    def test_longdouble_factors_preserve_antisymmetric_mode(self):
        # L (1,-1) = h (1,-1). At gap h² and u=0, Pi has eigenvalue -4.
        h = max(2.0**-53, np.finfo(np.longdouble).eps)
        a = np.longdouble(1)
        factors = np.array([[[a + h, a]], [[a, a + h]]])
        # Populate the decimal cache at a lower working precision before u=0.
        inputs = ([0, h * h, h * h], factors, [h / 4, 0])
        for name, result in (("batch", screen(*inputs, 1)), ("scalar", scalar_screen(*inputs))):
            with self.subTest(method=name):
                mode = result[1] @ [1, -1]
                np.testing.assert_allclose(mode, [-4 / 5, 4 / 5], rtol=0, atol=2e-15, equal_nan=False)

    def test_static_screening_preserves_energy_gaps(self):
        # At u=0, S = -4 L^2 / (gap + 4 L^2), independent of the energy origin.
        levels = np.array([0, 3 * 2.0**-53], dtype=np.longdouble)
        cases = (
            ([0, 3], 1, -4 / 7),
            ([2**53, 2**53 + 3], 1, -4 / 7),
            ([2**63 - 1, 2**63 + 2], 1, -4 / 7),
            ([2**64, 2**64 + 3], 1, -4 / 7),
            (levels, 2.0**-27, -2 / 5),
            (levels + 1, 2.0**-27, -2 / 5),
            (np.array([-(2**63), 2**63 - 1], dtype=np.int64), 2**31, -(2**64) / (2**65 - 1)),
        )
        for energies, factor, expected in cases:
            with self.subTest(energies=energies):
                inputs = (energies, [[[factor]]], [0])
                for actual in (screen(*inputs, 1), scalar_screen(*inputs)):
                    np.testing.assert_allclose(actual, [[[expected]]], rtol=0, atol=2e-15, equal_nan=False)

    def test_mixed_energy_shift(self):
        # Only the first transition couples. Its gap stays 3 Ha even if a
        # floating spectator would promote the whole sequence to float64.
        for shift in (0, 2**53):
            for levels in ([shift, shift + 3, shift + 8.0], (float(shift), shift + 3, shift + 8)):
                with self.subTest(levels=levels):
                    inputs = (levels, [[[1, 0]]], [0])
                    for actual in (screen(*inputs, 1), scalar_screen(*inputs)):
                        np.testing.assert_allclose(actual, [[[-4 / 7]]], rtol=0, atol=2e-15, equal_nan=False)

    def test_strong_screening_isolates_decimal_context(self):
        for trap in (None, FloatOperation, Inexact):
            with self.subTest(trap=trap), localcontext() as caller:
                caller.clear_flags()
                if trap is not None:
                    caller.traps[trap] = True
                    caller.flags[trap] = True
                before = caller.copy()
                actual = screen([0, 0.01], [[[1]]], [0], 1)
                np.testing.assert_allclose(actual, [[[-4 / 4.01]]], rtol=0, atol=2e-15, equal_nan=False)
                assert caller.flags == before.flags
                assert caller.traps == before.traps

    def test_frequency_blocks(self):
        _, (_, energies, factors, grid) = decks()
        expected = scalar_screen(energies, factors, grid)
        for size in (1, 3, grid.size, grid.size + 2):
            with self.subTest(block_size=size):
                actual = screen(energies, factors, grid, size)
                assert actual.shape == (7, 5, 5)
                assert actual.dtype == np.float64
                assert actual.flags.c_contiguous
                assert actual.strides == (200, 40, 8)
                assert np.isfinite(actual).all()
                np.testing.assert_array_equal(actual, actual.swapaxes(-1, -2))
                np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-14, equal_nan=False)
                np.testing.assert_array_equal(actual[0], actual[4])

    def test_swapped_frequency_slabs_fail(self):
        _, (_, energies, factors, grid) = decks()
        expected = scalar_screen(energies, factors, grid)
        actual = screen(energies, factors, grid, 3)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-14, equal_nan=False)
        corrupted = actual.copy(order="C")
        corrupted[[1, 2]] = actual[[2, 1]]  # Swap 0 and 10 Ha, keeping the same layout.
        assert corrupted.shape == actual.shape
        assert corrupted.strides == actual.strides
        with np.testing.assert_raises(AssertionError):
            np.testing.assert_allclose(corrupted, expected, rtol=0, atol=2e-14, equal_nan=False)

    def test_strided_inputs(self):
        _, (_, energies, factors, grid) = decks()
        energies = np.repeat(energies, 2)[::2]
        actual = screen(energies, factors, grid[::-2], np.int64(3))
        expected = scalar_screen(energies, factors, grid[::-2])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-14, equal_nan=False)

    def test_zero_interaction(self):
        actual = screen([-1, 1, 2], np.zeros((3, 1, 2), dtype=np.float32), [0], 4)
        np.testing.assert_array_equal(actual, np.zeros((1, 3, 3)), strict=True)

    def test_invalid_data(self):
        _, energies, factors, grid = next(decks())
        valid = {"energies": energies, "factors": factors, "frequencies": grid, "block_size": 1}
        invalid = {
            "energies": (
                [-1],
                [[-1, 1]],
                [0, 0],
                [1, -1],
                np.array([1, 0], dtype=np.uint64),
                [0, np.inf],
                [np.nan, 1],
                [0j, 1],
                [2**64, "3"],
                [2**64, None],
                [2**64, np.inf],
                [2**64, np.timedelta64(3, "ns")],
            ),
            "factors": (factors[0], factors[:0], factors[:, :0], factors[:, :, :0], factors * np.nan, factors + 0j),
            "frequencies": ([], -1, [[1]], [0, -1], [0, np.inf], [np.nan], [1j]),
            "block_size": (0, -1, 1.5, True, np.bool_(True), np.timedelta64(1, "ns"), np.timedelta64(1, "D")),
        }
        for argument, values in invalid.items():
            for value in values:
                with self.subTest(argument=argument, value=value), np.testing.assert_raises(ValueError):
                    screen(**(valid | {argument: value}))
