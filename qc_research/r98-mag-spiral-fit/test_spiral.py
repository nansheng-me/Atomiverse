"""Absolute tolerances are in meV/site for E and C, meV/bond for J."""

import unittest
from collections import deque

import numpy as np
from numpy.testing import assert_allclose
from pin import reference
from spiral import fit_spiral

ATOL = 1e-12


class TestSpiralFit(unittest.TestCase):
    def test_bond_energies_ranks_and_folded_coefficients(self):
        # Analytic folding of the three forward bonds, including the unused k=4.
        cases = {
            8: (4, [1.25, 2, -0.75, 0.5, 0]),
            7: (4, [1.25, 2, -0.75, 0.5]),
            6: (4, [1.25, 2, -0.75, 0.5]),
            5: (3, [1.25, 2, -0.25]),
            4: (3, [1.25, 2.5, -0.75]),
            3: (2, [0.75, 1.25]),
        }
        for n, (rank, expected) in cases.items():
            with self.subTest(n=n):
                pin = reference(n)
                np.testing.assert_equal(pin["full_rank"], rank)
                np.testing.assert_equal(pin["fit_rank"], rank)
                assert_allclose(pin["max_residual"], 0, rtol=0, atol=ATOL)
                energies = np.array(pin["energies"])
                q = 2 * np.pi * np.arange(n) / n
                analytic = 1.25 - 2 * np.cos(q) + 0.75 * np.cos(2 * q) - 0.5 * np.cos(3 * q)
                assert_allclose(energies, analytic, rtol=0, atol=ATOL)
                assert_allclose(energies[1:], energies[:0:-1], rtol=0, atol=ATOL)

                fit = fit_spiral(energies)
                assert_allclose(fit, expected, rtol=0, atol=ATOL)
                assert_allclose(fit[:rank], pin["fit"], rtol=0, atol=ATOL)
                harmonics = np.cos(q[:, None] * np.arange(1, n // 2 + 1))
                reconstructed = fit[0] - harmonics @ fit[1:]
                assert_allclose(reconstructed, energies, rtol=0, atol=ATOL)

    def test_five_points_hide_third_shell_until_held_out_pi(self):
        # The two-shell fit passes every grid check above. Treating the
        # absent third shell as zero gives a wrong physical model.
        folded = fit_spiral(reference(5)["energies"])
        with np.testing.assert_raises(AssertionError):
            assert_allclose([*folded[1:], 0], [2, -0.75, 0.5], rtol=0, atol=ATOL)

        # Direct antiparallel unit spins on an even periodic chain at q = pi.
        spins = np.tile([1.0, -1.0], 6)
        energy = 1.25 - sum(
            coupling * np.mean(spins * np.roll(spins, -r)) for r, coupling in enumerate([2, -0.75, 0.5], start=1)
        )
        assert_allclose(energy, 4.5, rtol=0, atol=ATOL)
        assert_allclose(folded @ [1, 1, -1], 3.5, rtol=0, atol=ATOL)
        resolved = fit_spiral(reference(7)["energies"])
        assert_allclose(resolved @ [1, 1, -1, 1], energy, rtol=0, atol=ATOL)

    def test_offset_changes_only_the_constant_in_a_strided_batch(self):
        energies = np.array(reference(6)["energies"])
        batch = np.column_stack((energies, energies + 3.0)).T
        expected = [[1.25, 2, -0.75, 0.5], [4.25, 2, -0.75, 0.5]]
        assert_allclose(fit_spiral(batch), expected, rtol=0, atol=ATOL)
        assert_allclose(fit_spiral(memoryview(batch)), expected, rtol=0, atol=ATOL)

    def test_two_dimensional_energy_buffer(self):
        # On three points C is the mean and J_1 = C - E(0).
        batch = np.array([[1.0, 4.0, 4.0], [4.0, 1.0, 1.0]])
        expected = [[3.0, 2.0], [2.0, -2.0]]
        for values in (batch, memoryview(batch)):
            with self.subTest(container=type(values).__name__):
                np.testing.assert_array_equal(fit_spiral(values), expected)

    def test_large_uniform_offset_preserves_all_three_exchanges(self):
        # For N=7 the three cosines sum to 3 at q=0 and -1/2 elsewhere.
        batch = [[-3.5] + [0.0] * 6, [999996.5] + [1000000.0] * 6]
        expected = [[-0.5, 1, 1, 1], [999999.5, 1, 1, 1]]
        assert_allclose(fit_spiral(batch), expected, rtol=0, atol=ATOL)

    def test_small_nyquist_shell_survives_centering(self):
        # For [a, b, -a, b], the even samples give C = J_2 and J_1 = -a.
        # The odd samples give C + J_2 = b, even when float64 rounds b-a to -a.
        # In the last row even a 64-bit significand loses b on subtraction.
        a = np.array([2.0**16, 2.0**54, 2.0**54])
        b = np.array([-(2.0**-37), -1.0, -(2.0**-10)])
        energies = np.column_stack((a, b, -a, b))
        expected = np.column_stack((b / 2, -a, b / 2))
        for values in (energies, energies.tolist()):
            with self.subTest(container=type(values).__name__):
                assert_allclose(fit_spiral(values), expected, rtol=0, atol=ATOL)

    def test_nyquist_uses_samples_before_positive_offset_is_removed(self):
        # The alternating sum is b, but subtracting b rounds both a-b and a/2-b.
        a, b = 2.0**54, 2.0**-12
        energies = np.array([a, a / 2, b, a / 2])
        for values in (energies, energies.tolist()):
            with self.subTest(container=type(values).__name__):
                assert_allclose(fit_spiral(values)[-1], -b / 4, rtol=0, atol=ATOL)

    def test_pure_nyquist_has_no_lower_shells(self):
        # E(q_m) = -a cos(M q_m) for N = 2M, including odd and even M.
        a = 2.0**54
        for m in (7, 9, 14, 18):
            with self.subTest(m=m):
                assert_allclose(fit_spiral([-a, a] * m), [0] * m + [a], rtol=0, atol=ATOL)

    def test_even_shells_leave_nyquist_isolated(self):
        # Equal shifts at m=0,9 add 4 to C and -8 to each positive even shell.
        a = 2.0**54
        energies = np.array([-a, a] * 9)
        energies[::9] += 36
        expected = [4, 0, -8, 0, -8, 0, -8, 0, -8, a]
        assert_allclose(fit_spiral(energies), expected, rtol=0, atol=ATOL)

    def test_opposite_extremes_cancel_in_second_shell(self):
        # At N=6, opposite samples add for k=2 and subtract for k=1,3.
        # The three pair means [0, b, b] give C = J_2 = 2b/3.
        a, b = 3.0 * 2**50, -3.0
        energies = np.array([a, b, b, -a, b, b])
        expected = [2 * b / 3, -2 * a / 3, 2 * b / 3, -a / 3]
        for values in (energies, energies.tolist()):
            with self.subTest(container=type(values).__name__):
                assert_allclose(fit_spiral(values), expected, rtol=0, atol=ATOL)

    def test_small_impulse_on_large_alternating_background(self):
        # The background [0, a] repeated three times has only DC and Nyquist.
        # An impulse b at m=0 contributes -2b/N to each interior shell.
        a, b = 2.0**54, 3.0 * 2**-14
        batch = np.array([[b, a, 0, a, 0, a], [b, 0, 0, 0, 0, 0]])
        for values in (batch, batch.tolist()):
            with self.subTest(container=type(values).__name__):
                assert_allclose(fit_spiral(values)[:, 1:3], -b / 3, rtol=0, atol=ATOL)

    def test_mean_after_opposite_pairs_cancel(self):
        # On this odd mesh only the sample at zero contributes to the mean.
        a, b = 2.0**54, 5.0 * 2**-14
        energies = np.array([b, a, -a, -a, a])
        for values in (energies, energies.tolist()):
            with self.subTest(container=type(values).__name__):
                assert_allclose(fit_spiral(values)[0], b / 5, rtol=0, atol=ATOL)

    def test_off_origin_pair_on_large_constant_background(self):
        # The two increments contribute -16 cos(2*pi*k/5) to shell k.
        a = 2.0**54
        energies = [a, a + 20, a, a, a + 20]
        expected = [a + 8, 4 * (1 - np.sqrt(5)), 4 * (1 + np.sqrt(5))]
        assert_allclose(fit_spiral(energies), expected, rtol=0, atol=ATOL)

    def test_impulse_breaks_exact_repetition_on_odd_mesh(self):
        # Seven identical cycles contribute only at multiples of seven.
        a = 2.0**54
        energies = np.tile([2 * a, a, a, a, a], 7)
        energies[0] += 280
        shells = np.arange(1, 18)
        for values in (energies, energies - energies[0]):
            with self.subTest(offset=values[0]):
                assert_allclose(fit_spiral(values)[1:][shells % 7 != 0], -2 * 280 / 35, rtol=0, atol=ATOL)

    def test_repeating_a_cycle_scales_shell_indices_only(self):
        a, b = 3.0 * 2**50, -3.0
        for repeats in (2, 4, 5, 7, 8, 10):
            energies = np.tile([a, b, b, -a, b, b], repeats)
            expected = np.zeros(3 * repeats + 1)
            expected[::repeats] = [2 * b / 3, -2 * a / 3, 2 * b / 3, -a / 3]
            for values in (energies, energies.tolist()):
                with self.subTest(repeats=repeats, container=type(values).__name__):
                    assert_allclose(fit_spiral(values), expected, rtol=0, atol=ATOL)

    def test_half_period_averaging_with_distinct_cycles(self):
        # Opposite unit shifts at m=0,6 add -1/3 to each odd exchange.
        a, b = 3.0 * 2**50, -3.0
        batch = np.tile([a, b, b, -a, b, b], (2, 2))
        batch[1, 0] += 1
        batch[1, 6] -= 1
        expected = np.zeros((2, 7))
        expected[:, ::2] = [2 * b / 3, -2 * a / 3, 2 * b / 3, -a / 3]
        expected[1, 1::2] = -1 / 3
        assert_allclose(fit_spiral(batch), expected, rtol=0, atol=ATOL)

    def test_rejects_asymmetry_before_rounding(self):
        extended = np.array(["100000", "100000", "100000.000000000002"], dtype=np.longdouble)
        for values in (extended, [0, 2**53, 2**53 + 1], np.array([0, 2**63, 2**63 + 1], dtype=np.uint64)):
            with self.subTest(values=values), np.testing.assert_raises_regex(ValueError, "agree"):
                fit_spiral(values)

    def test_opposite_sign_symmetry_under_strict_overflow(self):
        limit = np.finfo(np.longdouble).max
        with np.errstate(over="raise"):
            for a in (limit, -limit, ATOL):
                with self.subTest(a=a), np.testing.assert_raises_regex(ValueError, "agree"):
                    fit_spiral([0, a, -a])
            # Exactly at the tolerance the odd part cancels in the cosine fit.
            assert_allclose(fit_spiral([0, ATOL / 2, -ATOL / 2]), [0, 0], rtol=0, atol=ATOL)

    def test_rejects_integer_asymmetry_across_signed_limit(self):
        base = 2**63
        with np.testing.assert_raises_regex(ValueError, "agree"):
            fit_spiral([0, base - 1, base])

    def test_integer_shift_across_signed_limit_preserves_exchange(self):
        # At N=3 the excited pair lies 3 J_1 / 2 above E(0).
        base = 2**63
        fit = fit_spiral([base - 2, base + 1, base + 1])
        assert_allclose(fit, [base, 2], rtol=0, atol=ATOL)

    def test_rejects_asymmetry_even_with_large_energy_offset(self):
        batch = np.full((2, 5), 1000.0)
        batch[1, 2] += 1e-10
        with np.testing.assert_raises_regex(ValueError, "agree"):
            fit_spiral(batch)

    def test_rejects_missing_mesh_point(self):
        missing = np.ma.array([1, 2, 2], mask=[False, True, False])
        with np.testing.assert_raises(ValueError):
            fit_spiral(missing)

    def test_rejects_masked_row_inside_batch(self):
        row = np.ma.array([999.0, 2.0, 2.0], mask=[True, False, False])
        for batch in ([row], [[1, 2, 2], row], [[row]], deque([row])):
            with self.subTest(batch=batch), np.testing.assert_raises_regex(ValueError, "masked"):
                fit_spiral(batch)

    def test_rejects_unrepresentable_exchange_before_cast(self):
        # J_1 = -4a/3 exceeds float64 even though every sample is finite.
        a = np.finfo(np.float64).max
        with np.errstate(over="raise"), np.testing.assert_raises_regex(ValueError, "finite in float64"):
            fit_spiral([a, a, -a, -a, -a, a])

    def test_exchange_at_and_just_beyond_float64_limit(self):
        # For [-a, b, b], J_1 = 2(a + b)/3. One step past b = a/2
        # puts J_1 one third of a spacing past a, which rounds back to a.
        for a in (np.finfo(np.float64).max, np.finfo(np.float64).min):
            with self.subTest(a=a):
                np.testing.assert_array_equal(fit_spiral([-a, a / 2, a / 2]), [0, a])
                b = np.nextafter(a / 2, a)
                with np.testing.assert_raises_regex(ValueError, "finite in float64"):
                    fit_spiral([-a, b, b])

    def test_seven_point_exchange_at_float64_limit(self):
        # The six nonzero mesh points have cosine sum -1 for each shell.
        # Thus C = 0 and J_k = -2(-3a - a/2)/7 = a exactly.
        a = np.longdouble(np.finfo(np.float64).max)
        row = np.array([-3 * a] + [a / 2] * 6)
        expected = np.array([0, a, a, a])
        np.testing.assert_array_equal(fit_spiral(row), expected)
        batch = np.stack([row, -row, np.zeros_like(row)])
        np.testing.assert_array_equal(fit_spiral(batch), [expected, -expected, np.zeros_like(expected)])
        batch[0, 0] = np.nextafter(-3 * a, -4 * a)
        for sign in (-1, 1):
            with self.subTest(sign=sign), np.testing.assert_raises_regex(ValueError, "finite in float64"):
                fit_spiral(sign * batch)

    def test_tiny_impulse_separates_in_range_and_overflowing_even_shells(self):
        # On 22 points, replacing a/2 at m=0,11 by b,-10a gives
        # J_even = a - b/11. Both exchanges round to the same float64.
        a = np.longdouble(np.finfo(np.float64).max)
        row = np.full(22, a / 2)
        row[0], row[11] = 2.0**-80, -10 * a
        np.testing.assert_array_equal(fit_spiral(row)[2::2], a)
        row[0] *= -1
        with np.testing.assert_raises_regex(ValueError, "finite in float64"):
            fit_spiral(row)

    def test_rejects_invalid_samples(self):
        for values in ([], 1.0, [0, np.nan, np.nan], [np.inf, 1, 1], [1, 2j, 2j]):
            with self.subTest(values=values), np.testing.assert_raises(ValueError):
                fit_spiral(values)
