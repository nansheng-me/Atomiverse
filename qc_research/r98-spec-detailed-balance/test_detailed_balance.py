"""Check the signed spectrum and equal-time sum independently."""

import unittest
from decimal import Decimal
from fractions import Fraction
from functools import partial
from math import cos, exp, log, pi, sin
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_raises_regex
from pin import BETA, J, Q, pins
from spectrum import spectrum

close = partial(assert_allclose, rtol=0, atol=1e-12, equal_nan=False)


def check_balance(beta, omega, forward, opposite):
    """Compare S(-q,-omega) with the thermally scaled S(q,omega) in all bins."""
    close(opposite[::-1], np.exp(-beta * omega) * forward, err_msg="detailed balance")


def check_sum(weights, static):
    close(weights.sum(axis=-1), static, err_msg="equal-time sum")


class TestDetailedBalance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.omega, cls.weights, cls.static = spectrum(J, BETA, Q)

    def test_signed_lines_and_static_trace(self):
        close(J, 1.5)
        close(BETA, [log(2) / J, log(4) / J])
        close(Q, [0, pi / 3, -pi / 3, pi, -pi])
        assert np.isfinite(self.weights).all()
        assert (self.weights >= 0).all()
        assert self.weights.shape == (2, 5, 3)
        assert self.static.shape == (2, 5)
        references = {(row["beta"], row["q"]): row for row in pins()}
        for i, beta in enumerate(BETA):
            for j, q in enumerate(Q):
                with self.subTest(beta=beta, q=q):
                    ref = references[beta, q]
                    close(self.omega, ref["omega"])
                    close(self.weights[i, j], ref["weights"])
                    close(self.static[i, j], ref["static"])
                    check_sum(self.weights[i, j], ref["static"])
        check_sum(self.weights, self.static)

    def test_adjacent_integer_momenta_keep_distinct_phases(self):
        a = 2**53
        _, weights, static = spectrum(1.0, [1.0], [a, a + 1])
        # Evaluate cos(a + 1) without rounding the argument back to a.
        cosines = np.array([cos(a), cos(a) * cos(1) - sin(a) * sin(1)])
        r = exp(-1)
        partition = 1 + 3 * r
        close(weights[0, :, 2], (1 - cosines) / (4 * partition))
        close(static[0], 1 / 4 + cosines * (r - 1) / (4 * partition))

    def test_fractional_momenta_keep_distinct_phases(self):
        base = 2**50
        offset = 1 / 8
        shifted = cos(base) * cos(offset) - sin(base) * sin(offset)
        cosines = np.array([cos(base), shifted])
        cases = [[base, Fraction(base) + Fraction(1, 8)], [base, Decimal(base) + Decimal("0.125")]]
        if np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant:
            cases.append(np.array([0, offset], dtype=np.longdouble) + base)
        for q in cases:
            with self.subTest(dtype=type(q[1])):
                assert q[1] - q[0] == offset
                _, weights, static = spectrum(J, [log(4) / J], q)
                close(weights[0, :, 2], (1 - cosines) / 7)
                close(static[0], 1 / 4 - 3 * cosines / 28)

    def test_fraction_with_numpy_integer_components(self):
        q = [Fraction(1, 10000), Fraction(np.int64(1), np.int64(10000))]
        _, weights, static = spectrum(J, [log(4) / J], q)
        c = cos(1 / 10000)
        for lines, trace in zip(weights[0], static[0], strict=True):
            close(lines, [(1 - c) / 28, (1 + c) / 14, (1 - c) / 7])
            close(trace, 1 / 4 - 3 * c / 28)

    def test_exact_momenta_at_large_exponents(self):
        # The double-angle identity keeps the reference argument within float64.
        base = 2 ** min(1024, np.finfo(np.longdouble).maxexp - 1)
        half = base // 2
        c = 2 * cos(half) ** 2 - 1
        s = 2 * sin(half) * cos(half)
        shifted = c * cos(1 / 8) - s * sin(1 / 8)
        cosines = np.array([c, shifted, c * cos(1) - s * sin(1)])
        for exact in (Fraction, Decimal):
            with self.subTest(exact=exact):
                q = [exact(base), exact(f"{base}.125"), exact(-base - 1)]
                _, weights, static = spectrum(J, [log(4) / J], q)
                close(weights[0, :, 2], (1 - cosines) / 7)
                close(static[0], 1 / 4 - 3 * cosines / 28)

    def test_detailed_balance_at_opposite_momenta(self):
        for i, beta in enumerate(BETA):
            for j, q in enumerate(Q):
                with self.subTest(beta=beta, q=q):
                    forward = self.weights[i, j]
                    if q:
                        assert forward[0] > 0 and forward[2] > 0
                    if abs(q) == pi / 3:
                        assert forward[1] > 0
                    check_balance(beta, self.omega, forward, self.weights[i, Q.index(-q)])

    def test_low_temperature_emission_preserves_detailed_balance(self):
        # At pi the absorption tends to 1/2. Its reverse is subnormal in float64 at beta J = 740.
        beta = np.longdouble(740)
        omega, weights, static = spectrum(np.longdouble(1), [beta], [pi, -pi])
        close(weights[0, :, 2], 1 / 2)
        assert (weights[0, :, 0] > 0).all()
        check_sum(weights, static)
        if np.finfo(np.longdouble).maxexp > np.finfo(float).maxexp:
            check_balance(beta, omega, weights[0, 0], weights[0, 1])

    def test_reversed_frequencies_preserve_sum_but_break_balance(self):
        # Reassign the two inelastic lines at both q and -q without changing populations.
        beta = log(4) / J
        i = BETA.index(beta)
        reversed_lines = self.weights[i, :, ::-1]
        check_sum(reversed_lines, self.static[i])
        forward, opposite = reversed_lines[Q.index(pi)], reversed_lines[Q.index(-pi)]
        close(forward, [2 / 7, 0, 1 / 14])
        close(opposite[0] - exp(-beta * J) * forward[2], 15 / 56)
        with assert_raises_regex(AssertionError, "detailed balance"):
            check_balance(beta, self.omega, forward, opposite)

    def test_missing_elastic_line_breaks_sum(self):
        j = Q.index(pi / 3)
        inelastic = self.weights[:, j].copy()
        inelastic[:, 1] = 0
        with assert_raises_regex(AssertionError, "equal-time sum"):
            check_sum(inelastic, self.static[:, j])

    def test_elastic_weight_between_distinct_degenerate_states(self):
        # Mix |up up> and |down down> so the q=0 operator is entirely off diagonal.
        vectors = np.array([[0, 0, 1, 1], [1, 1, 0, 0], [-1, 1, 0, 0], [0, 0, 1, -1]]) / np.sqrt(2)
        energies = np.array([-0.75, 0.25, 0.25, 0.25])
        with patch("numpy.linalg.eigh", return_value=(energies, vectors)):
            _, weights, static = spectrum(J, BETA, [0])
        close(weights[:, 0], [[0, 1 / 5, 0], [0, 1 / 7, 0]])
        check_sum(weights, static)

    def test_unmatched_gap_is_rejected(self):
        energies = np.array([-0.75, 0.25, 0.25, 0.26])
        with (
            patch("numpy.linalg.eigh", return_value=(energies, np.eye(4))),
            assert_raises_regex(ArithmeticError, "unmatched dimer energy gap"),
        ):
            spectrum(J, BETA, Q)

    def test_smallest_exchange_preserves_inelastic_lines(self):
        # At beta = 1, exp(-J) rounds to 1. Only singlet-triplet transitions survive at pi.
        exchange = np.finfo(float).smallest_subnormal
        omega, weights, static = spectrum(exchange, [1.0], [pi])
        np.testing.assert_array_equal(omega, [-exchange, 0, exchange])
        close(weights[0, 0], [1 / 8, 0, 1 / 8])
        close(static[0, 0], 1 / 4)

    def test_subnormal_exchange_preserves_detailed_balance(self):
        # J is three quarters of the smallest positive float64.
        beta = np.ldexp(np.longdouble(1), 1074)
        for exchange in (np.longdouble(0.75) / beta, Fraction(3, 2**1076)):
            with self.subTest(exchange=exchange):
                omega, weights, _ = spectrum(exchange, [beta], [pi, -pi])
                check_balance(beta, omega, weights[0, 0], weights[0, 1])
                close(beta * omega, [-0.75, 0, 0.75])

    def test_large_exchange_preserves_ground_state_population(self):
        largest = np.finfo(float).max
        with np.errstate(over="raise", invalid="raise"):
            _, weights, static = spectrum(largest, [0, largest], [pi])
        close(weights[:, 0], [[1 / 8, 0, 1 / 8], [0, 0, 1 / 2]])
        check_sum(weights, static)

    def test_beta_is_scaled_before_rounding(self):
        # The singlet-triplet Boltzmann ratio is exp(-1) for each exact input.
        large = 2**1024
        beta = [large, Fraction(large), Decimal(large), np.array(large, dtype=object)]
        omega, weights, static = spectrum(2.0**-1024, beta, [pi])
        np.testing.assert_array_equal(omega, [-(2.0**-1024), 0, 2.0**-1024])
        r = exp(-1)
        absorption = 1 / (2 * (1 + 3 * r))
        for row in weights[:, 0]:
            close(row, [r * absorption, 0, absorption])
        close(static[:, 0], (1 + r) * absorption)

    def test_beta_is_validated_before_rounding(self):
        for value in (Decimal("-1e-400"), Fraction(-1, 10**400), Decimal("NaN"), np.inf):
            with self.subTest(value=value), assert_raises_regex(ValueError, "beta"):
                spectrum(2.0**-1024, [value], [pi])

    def test_wrapped_complex_scalars_are_rejected(self):
        x = np.array(np.complex128(1 + 2j), dtype=object)
        for args in ((x, BETA, Q), (J, [x], Q), (J, BETA, [x])):
            with self.subTest(args=args), assert_raises_regex(ValueError, "must be real"):
                spectrum(*args)

    def test_unsigned_exchange_keeps_negative_frequency(self):
        omega, _, _ = spectrum(np.uint64(2), BETA, Q)
        close(omega, [-2, 0, 2])

    def test_complex_temperature_in_mixed_vector_is_rejected(self):
        for real in (Decimal("0.5"), "0.5"):
            with self.subTest(real=real), assert_raises_regex(ValueError, "must be real"):
                spectrum(J, [real, np.complex64(1 + 2j)], Q)

    def test_complex_momentum_in_mixed_vector_is_rejected(self):
        for value in (np.complex128(1 + 2j), np.complex128(1)):
            q = np.array([Fraction(1, 8), value], dtype=object)
            with self.subTest(value=value), assert_raises_regex(ValueError, "must be real"):
                spectrum(J, BETA, q)

    def test_invalid_inputs(self):
        with assert_raises_regex(ValueError, "real scalar"):
            spectrum(1j, BETA, Q)
        with assert_raises_regex(ValueError, "must be real"):
            spectrum(J, BETA, np.array([1 + 1j]))
        with assert_raises_regex(ValueError, "exchange"):
            spectrum(0, BETA, Q)
        with assert_raises_regex(ValueError, "beta"):
            spectrum(J, [-1], Q)
        with assert_raises_regex(ValueError, "q"):
            spectrum(J, BETA, [np.nan])
