"""CPU optics regression against the analytic rank-one singlet model."""

import unittest
from fractions import Fraction

import numpy as np
from fixtures.bse.bse import solve
from optics import spectrum
from pin import reference

STICK_ATOL = 1e-13
DENSITY_ATOL = 1e-11


class TestOptics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pin = reference()
        factor = cls.pin["factor_sqrt_Ha"]
        roots = solve(cls.pin["eps_Ha"], np.multiply.outer(factor, factor), cls.pin["nocc"])
        cls.energies = roots["singlet"]
        cls.vectors = roots["singlet_vectors"]
        cls.dipoles = np.array(cls.pin["dipoles_bohr"])
        cls.grid = cls.pin["grid_Ha"]

    def test_dark_root_and_bright_onset(self):
        np.testing.assert_allclose(self.energies, self.pin["energies_Ha"], atol=STICK_ATOL, rtol=0, equal_nan=False)
        for signs in ([1, 1, 1], [-1, 1, -1], [1, -1, 1]):
            with self.subTest(signs=signs):
                result = spectrum(self.energies, self.vectors * signs, self.dipoles, self.grid)
                np.testing.assert_array_equal(result["bright"], self.pin["bright"])
                for key in ("strengths", "first_bright_Ha", "absorption_per_Ha"):
                    atol = DENSITY_ATOL if key == "absorption_per_Ha" else STICK_ATOL
                    np.testing.assert_allclose(result[key], self.pin[key], atol=atol, rtol=0, equal_nan=False)
                # The dark root still sees the tails of both bright lines.
                assert result["absorption_per_Ha"][0] > 0

    def test_wrong_coherence_and_onsets_fail(self):
        result = spectrum(self.energies, self.vectors, self.dipoles, self.grid)
        contributions = self.vectors[:, 0, None] * self.dipoles
        incoherent = (4 / 3) * self.energies[0] * np.sum(contributions**2)
        expected = self.pin["strengths"][0]
        np.testing.assert_allclose(result["strengths"][0], expected, atol=STICK_ATOL, rtol=0, equal_nan=False)
        with np.testing.assert_raises(AssertionError):
            np.testing.assert_allclose(incoherent, expected, atol=STICK_ATOL, rtol=0, equal_nan=False)

        onset = self.pin["first_bright_Ha"]
        np.testing.assert_allclose(result["first_bright_Ha"], onset, atol=STICK_ATOL, rtol=0, equal_nan=False)
        for index in (0, result["strengths"].argmax()):
            with self.subTest(index=index), np.testing.assert_raises(AssertionError):
                np.testing.assert_allclose(self.energies[index], onset, atol=STICK_ATOL, rtol=0, equal_nan=False)

    def test_cancellation_preserves_strength_under_row_permutation(self):
        # The normalized column projects both orders onto b. At E = 3/4,
        # the strength is exactly b^2, including the smallest binary64 value.
        for a, b, eta, onset in ((2.0**40, 2.0**-14, 0.005, 0.75), (1.0, 2.0**-537, 2.0**-1074, None)):
            for row in ([a, b, -a, b], [a, -a, b, b]):
                with self.subTest(row=row):
                    dipoles = [[x, 0, 0] for x in row]
                    result = spectrum([0.75], [[0.5]] * 4, dipoles, [0.75], eta=eta)
                    assert result["strengths"][0] == b**2
                    assert result["bright"][0] == (onset is not None)
                    assert result["first_bright_Ha"] == onset
                    expected = (b**2 / eta) / np.pi
                    np.testing.assert_array_max_ulp(result["absorption_per_Ha"], [expected], maxulp=1)

    def test_cancellation_between_rounded_products(self):
        # The 2^40 terms cancel, leaving (3 * 2^-12 - 2^-10) / 4 = -2^-14.
        # Rounding the second product to binary64 first erases this residual.
        column = [[0.25], [0.75], [0.25], [0.25], [0.5]]
        values = [-(3 * 2.0**40 + 2.0**-10), 2.0**40 + 2.0**-12, 0, 0, 0]
        result = spectrum([0.75], column, [[x, 0, 0] for x in values], [0.75])
        assert result["strengths"][0] == 2.0**-28
        assert result["bright"][0]
        assert result["first_bright_Ha"] == 0.75
        np.testing.assert_array_max_ulp(result["absorption_per_Ha"], [2.0**-28 / (np.pi * 0.005)], maxulp=1)

    def test_cancellation_beyond_binary64_partial_sum(self):
        # The x terms sum to zero even though 11a/8 overflows. The y
        # projection is 64/64, so a normalized column has unit strength.
        a = 1.5 * 2.0**1023
        for values in ([a, -a] * 11, [a] * 11 + [-a] * 11):
            with self.subTest(first_pair=values[:2]):
                dipoles = [[x, 0.125, 0] for x in values + [0] * 42]
                result = spectrum([0.75], [[0.125]] * 64, dipoles, [0.75])
                assert result["strengths"][0] == 1.0
                assert result["bright"][0]
                assert result["first_bright_Ha"] == 0.75
                np.testing.assert_array_max_ulp(result["absorption_per_Ha"], [1 / (np.pi * 0.005)], maxulp=1)

    def test_zero_dipoles(self):
        result = spectrum(self.energies, self.vectors, np.zeros_like(self.dipoles), self.grid)
        assert result["first_bright_Ha"] is None
        assert not result["bright"].any()
        np.testing.assert_array_equal(result["strengths"], np.zeros_like(self.energies))
        np.testing.assert_array_equal(result["absorption_per_Ha"], np.zeros_like(self.grid))

    def test_rotated_dipole_at_bright_cutoff(self):
        # At E = 3/4, f is the squared norm. The last two x values
        # straddle the cutoff even though both strengths round to 1e-10.
        x, y, z = (n / 10700000 for n in (10, 57, 90))
        for steps, bright in ((0, False), (15, False), (16, True)):
            a = x + steps * np.spacing(x)
            exact = sum(Fraction(v) ** 2 for v in (a, y, z))
            assert (exact > Fraction(1, 10**10)) == bright
            strengths = []
            for dipole in ((a, y, z), (a, z, -y)):
                with self.subTest(dipole=dipole):
                    result = spectrum([0.75], [[1]], [dipole], [0.75])
                    strengths.append(result["strengths"][0])
                    assert result["bright"][0] == bright
                    assert result["first_bright_Ha"] == (0.75 if bright else None)
            assert strengths[0] == strengths[1]

    def test_cutoff_uses_unrounded_projection(self):
        # One quarter of a spacing crosses the cutoff but disappears
        # when the x projection is rounded to binary64.
        x, y, z = (n / 10700000 for n in (10, 57, 90))
        a = x + 15 * np.spacing(x)
        step = np.spacing(x) / 4
        assert a + step == a
        exact = (Fraction(a) + Fraction(step)) ** 2 + Fraction(y) ** 2 + Fraction(z) ** 2
        assert exact > Fraction(1, 10**10)
        dipoles = [[2 * a, 2 * y, 2 * z], [2 * step, 0, 0], [0, 0, 0], [0, 0, 0]]
        result = spectrum([0.75], [[0.5]] * 4, dipoles, [0.75])
        assert result["bright"][0]
        assert result["first_bright_Ha"] == 0.75

    def test_threshold_stick_still_contributes(self):
        # A single normalized root in a two-transition basis. At E = 3/4,
        # (4/3) E cancels. The rounded squares sum to 1e-10, while
        # the exact squared norm of the binary64 inputs is just below it.
        result = spectrum([0.75], [[1], [0]], [[6e-6, 8e-6, 0], [0, 0, 1]], [0.75], eta=0.01)
        assert result["strengths"][0] == self.pin["bright_threshold"]
        assert not result["bright"][0]
        assert result["first_bright_Ha"] is None
        np.testing.assert_allclose(result["absorption_per_Ha"], [1e-8 / np.pi], atol=1e-22, rtol=0, equal_nan=False)

    def test_unit_strength_peak_at_extreme_widths(self):
        # At resonance the unit-strength Lorentzian peaks at 1 / (pi eta).
        for eta in (1e-155, 1e-200, 1e155, 2.0**-1025):
            with self.subTest(eta=eta):
                result = spectrum([0.75], [[1]], [[1, 0, 0]], [0.75], eta=eta)
                peak = result["absorption_per_Ha"][0]
                expected = 1 / (np.pi * eta)
                np.testing.assert_allclose(peak, expected, atol=np.spacing(expected), rtol=0, equal_nan=False)

    def test_strength_at_binary64_limit(self):
        # At E = 9/16 the exact strength is 3d²/4. Rounding the scaled
        # square first can push the restored strength up to 2^1024.
        dipole = 1.5482003035190314e154
        eta = 2.0**1023
        exact = 3 * Fraction(dipole) ** 2 / 4
        assert exact <= np.finfo(float).max
        with np.errstate(over="raise"):
            result = spectrum([0.5625], [[1]], [[dipole, 0, 0]], [0.5625], eta=eta)
        assert result["strengths"][0] == float(exact)
        assert result["bright"][0]
        assert result["first_bright_Ha"] == 0.5625
        expected = float(exact / Fraction(eta)) / np.pi
        np.testing.assert_array_max_ulp(result["absorption_per_Ha"], [expected], maxulp=1)

    def test_peak_at_binary64_limit(self):
        # At E = 3/4, f = 25². Evaluating 625/(π eta) with 80 decimal
        # digits and the exact binary64 width gives one step below max.
        eta = 1.1066609478936803e-306
        with np.errstate(over="raise"):
            result = spectrum([0.75], [[1]], [[25, 0, 0]], [0.75], eta=eta)
        assert result["strengths"][0] == 625
        assert result["absorption_per_Ha"][0] == np.nextafter(np.finfo(float).max, 0)

    def test_half_height_sum_at_binary64_limit(self):
        # Both roots lie one half-width from the midpoint. The sum
        # 2(E1 + E2)d²/(3π eta) rounds to max at 80 decimal digits.
        eta = 37 / 256
        energies = [0.75, 0.75 + 2 * eta]
        dipoles = [[8.27268463626243e153, 0, 0]] * 2
        with np.errstate(over="raise"):
            result = spectrum(energies, np.eye(2), dipoles, [0.75 + eta], eta=eta)
        assert result["absorption_per_Ha"][0] == np.finfo(float).max

    def test_subnormal_strength_peak(self):
        # At E = 3/4 the squared dipole is the smallest positive binary64
        # strength. Dividing by pi before accounting for eta rounds it to zero.
        dipole = 2.0**-537
        strength = dipole**2
        for eta in (2.0**-511, strength):
            with self.subTest(eta=eta):
                result = spectrum([0.75], [[1]], [[dipole, 0, 0]], [0.75], eta=eta)
                assert result["strengths"][0] == strength
                expected = (strength / eta) / np.pi
                peak = result["absorption_per_Ha"][0]
                np.testing.assert_allclose(peak, expected, atol=np.spacing(expected), rtol=0, equal_nan=False)

    def test_peak_uses_unrounded_subnormal_strength(self):
        # d² = eta gives a peak of 4E/(3 pi). The stick is 1/4, 3/2
        # or just over 5/2 times the smallest positive binary64 value.
        eta = 2.0**-1074
        dipole = 2.0**-537
        for energy in (0.1875, 1.125, 1.8750000000000002):
            with self.subTest(energy=energy):
                ratio = 4 * Fraction(energy) / 3
                result = spectrum([energy], [[1]], [[dipole, 0, 0]], [energy], eta=eta)
                assert result["strengths"][0] == float(ratio * Fraction(eta))
                assert not result["bright"][0]
                assert result["first_bright_Ha"] is None
                np.testing.assert_array_max_ulp(result["absorption_per_Ha"], [float(ratio) / np.pi], maxulp=1)

    def test_peak_survives_underflow_in_dipole_products(self):
        # A uniform column of 1/64 gives 2048 eta in both arrangements.
        # With four rows even the entire projection can round to zero.
        energy, eta = 2.0**1023, 2.0**-1074
        for coefficient, values, moment in (
            (1 / 64, [32 * eta] * 4096, 2048 * Fraction(eta)),
            (1 / 64, [64 * eta, 0] * 2048, 2048 * Fraction(eta)),
            (0.5, [eta, 0, 0, 0], Fraction(eta) / 2),
        ):
            with self.subTest(first=values[0]):
                column = [[coefficient]] * len(values)
                dipoles = [[x, 0, 0] for x in values]
                result = spectrum([energy], column, dipoles, [energy], eta=eta)
                assert result["strengths"][0] == 0
                assert not result["bright"][0]
                assert result["first_bright_Ha"] is None
                expected = float(4 * Fraction(energy) * moment**2 / (3 * Fraction(eta))) / np.pi
                np.testing.assert_array_max_ulp(result["absorption_per_Ha"], [expected], maxulp=1)

    def test_energy_rescues_subnormal_strength(self):
        # (4/3) E = 4 makes the strength representable even though 2^-1076 is not.
        eta = 2.0**-1074
        result = spectrum([3.0], [[1]], [[2.0**-538, 0, 0]], [3.0], eta=eta)
        assert result["strengths"][0] == eta
        assert not result["bright"][0]
        assert result["first_bright_Ha"] is None
        expected = 1 / np.pi
        np.testing.assert_array_max_ulp(result["absorption_per_Ha"], [expected], maxulp=1)

    def test_subnormal_tail(self):
        # Strength equals detuning. The correction (eta / detuning)^2 is
        # far below one spacing of the resulting density.
        eta = 2.0**-1074
        detuning = 2.0**-48
        result = spectrum([0.75], [[1]], [[2.0**-24, 0, 0]], [0.75 + detuning], eta=eta)
        assert result["strengths"][0] == detuning
        expected = (eta / detuning) / np.pi
        np.testing.assert_array_max_ulp(result["absorption_per_Ha"], [expected], maxulp=1)

    def test_subnormal_tails_sum_before_rounding(self):
        # With f = E^2 each tail at zero is eta/pi to far better than
        # one spacing. Individually they round to zero, together to 5 eta.
        eta = 2.0**-1074
        u = np.arange(16, 32) / 16
        energies = 0.75 * u**2
        dipoles = [[0.75 * x, 0, 0] for x in u]
        result = spectrum(energies, np.eye(len(u)), dipoles, [0.0], eta=eta)
        np.testing.assert_array_equal(result["strengths"], energies**2)
        np.testing.assert_array_equal(result["absorption_per_Ha"], [5 * eta])

    def test_tail_beyond_binary64_detuning(self):
        # At w = -E and eta = E the denominator is 5 E^2, even when 2 E overflows.
        energy = 2.0**1023
        result = spectrum([energy], [[1]], [[1, 0, 0]], [-energy], eta=energy)
        expected = 4 / (15 * np.pi)
        np.testing.assert_array_max_ulp(result["absorption_per_Ha"], [expected], maxulp=1)

    def test_invalid_inputs(self):
        for change in (
            {"energies": [0, 1, 2]},
            {"energies": [1, 3, 2]},
            {"energies": [1, 1, 2]},
            {"energies": [1, 2, np.inf]},
            {"vectors": np.eye(2)},
            {"vectors": np.ones((2, 3))},
            {"vectors": self.vectors + 1j},
            {"dipoles": self.dipoles[:, :2]},
            {"dipoles": np.full((3, 3), np.nan)},
            {"grid": [[1]]},
            {"grid": [np.nan]},
            {"eta": 0},
            {"eta": -0.01},
            {"eta": np.inf},
            {"eta": [0.005]},
        ):
            inputs = {"energies": self.energies, "vectors": self.vectors, "dipoles": self.dipoles, "grid": self.grid}
            with self.subTest(change=change), np.testing.assert_raises(ValueError):
                spectrum(**(inputs | change))
