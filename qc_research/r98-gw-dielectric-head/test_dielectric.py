"""Static screening regression against exact limits and direct dense inversion."""

import unittest
import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
from dielectric import solve
from pin import POINTS, dense


def check(actual, expected):
    np.testing.assert_array_equal(np.isfinite(actual), True)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13, equal_nan=False)


class TestDielectric(unittest.TestCase):
    def test_raw_powers_and_symmetrization(self):
        q = np.asarray(POINTS[:-1])
        s = solve(q)
        a = 1 + q**2
        coefficient = np.column_stack((a / 2 + 1 / 8, 1 / 4 + 1j * a / 4))
        check(s.raw_head / q**2, -(a**2 + 1 / 4))
        check(s.raw_wing / q[:, None], -coefficient)
        check(s.raw_body, -np.array([[5, 2 - 2j], [2 + 2j, 5]]) / 16)
        check(s.head, 1 + a**2 + 1 / 4)
        check(s.wing, np.sign(q[:, None]) * coefficient)

    def test_dense_head_wings_and_local_fields(self):
        tiny = 2.0**-515
        momenta = (*POINTS, tiny, -tiny)
        s = solve(momenta)
        # q² is subnormal here. An absolute tolerance alone would allow a zero raw head.
        np.testing.assert_array_equal(s.raw_head[-2:], -1.25 * tiny**2)
        check(s.head[-2:], 2.25)
        for value in s:
            assert value.dtype == np.complex128
        for i, q in enumerate(momenta):
            with self.subTest(q=q):
                e, g = dense(q)
                check(s.head[i], e[0, 0])
                check(s.wing[i], e[1:, 0])
                check(s.upper_wing[i], e[0, 1:])
                check(np.eye(2) - s.raw_body, e[1:, 1:])
                check(s.macroscopic[i], 1 / g[0, 0])
                check(s.inverse_head[i], g[0, 0])
                check(s.inverse_wing[i], g[1:, 0])
                check(s.inverse_upper_wing[i], g[0, 1:])

    def test_wing_direction_before_rounding(self):
        tiny = Fraction(1, 10**400)
        s = solve([-tiny, -0.0, 0, tiny])
        direction = np.array([-1, 1, 1, 1])[:, None]
        check(s.wing, direction * np.array([5 / 8, (1 + 1j) / 4]))
        check(s.inverse_wing, direction * np.array([-194, -64 - 64j]) / 821)

    def test_dense_float32_momentum(self):
        q = np.float32(0.01)
        check(dense(q), dense(float(q)))

    def test_dense_tiny_momenta(self):
        with np.errstate(all="raise"):
            for q in (1e-310, -1e-310, Fraction(-1, 10**400)):
                with self.subTest(q=q):
                    e, g = dense(q)
                    sign = -1 if q < 0 else 1
                    check(e[:, 0], [2.25, sign * 5 / 8, sign * (1 + 1j) / 4])
                    check(g[:, 0], np.array([433, -194 * sign, (-64 - 64j) * sign]) / 821)

    def test_rounded_subnormal_response(self):
        # At these momenta 1 + q² rounds to 1. Compute the raw limit in rationals
        # before rounding to binary64, including where q² alone would round to zero.
        near = (1 + 2.0**-25) * 2.0**-512
        q = np.array([near, -near, 1e-154, -1e-154, 0.66 * 2.0**-537, -1e-200])
        with np.errstate(all="raise"):
            s = solve(q)
        expected = [float(-5 * Fraction(v) ** 2 / 4) for v in q]
        np.testing.assert_array_max_ulp(s.raw_head.real, expected, maxulp=1)
        np.testing.assert_array_equal(s.raw_head.real[-2:], expected[-2:])
        np.testing.assert_array_equal(s.raw_head.imag, 0)
        check(s.raw_wing / q[:, None], np.broadcast_to([-5 / 8, -(1 + 1j) / 4], s.raw_wing.shape))
        check(s.head, 2.25)
        check(s.macroscopic, 821 / 433)
        check(s.inverse_head, 433 / 821)
        check(s.inverse_wing, np.sign(q[:, None]) * np.array([-194, -64 - 64j]) / 821)

    def test_positive_definiteness_and_inverse_residual(self):
        s = solve(POINTS)
        for i, q in enumerate(POINTS):
            with self.subTest(q=q):
                e = np.block(
                    [
                        [s.head[i], s.upper_wing[i]],
                        [s.wing[i, :, None], np.eye(2) - s.raw_body],
                    ]
                )
                check(e, e.conj().T)
                assert np.linalg.eigvalsh(e).min() > 0
                column = np.r_[s.inverse_head[i], s.inverse_wing[i]]
                row = np.r_[s.inverse_head[i], s.inverse_upper_wing[i]]
                check(row, column.conj())
                check(e @ column, [1, 0, 0])
                check(row @ e, [1, 0, 0])
                check(s.macroscopic[i] * s.inverse_head[i], 1)

    def test_exact_right_limit(self):
        s = solve([0.0])
        check(s.raw_head, 0)
        check(s.raw_wing, 0)
        # At 0+, 16 E has Gaussian integer entries. Verify the pin by multiplication.
        e16 = np.array([[36, 10, 4 - 4j], [10, 21, 2 - 2j], [4 + 4j, 2 + 2j, 21]])
        numerator = np.array([433, -194, -64 - 64j])
        np.testing.assert_array_equal(e16 @ numerator, [16 * 821, 0, 0])
        check(np.r_[s.inverse_head[0], s.inverse_wing[0]], numerator / 821)
        check(s.macroscopic, 821 / 433)

    def test_momentum_reversal(self):
        q = np.array([2.0**-4, 2.0**-20])
        plus, minus = solve(q), solve(-q)
        check(minus.head, plus.head)
        check(minus.inverse_head, plus.inverse_head)
        check(minus.macroscopic, plus.macroscopic)
        check(minus.wing, -plus.wing)
        check(minus.upper_wing, -plus.upper_wing)
        check(minus.inverse_wing, -plus.inverse_wing)
        check(minus.inverse_upper_wing, -plus.inverse_upper_wing)

    def test_quadratic_approach_to_limit(self):
        s = solve([2.0**-4, 2.0**-5, 2.0**-6])
        error = np.abs(s.macroscopic - 821 / 433)
        for ratio in error[:-1] / error[1:]:
            assert 3.95 <= ratio <= 4.05

    def test_dropping_local_fields_fails_dense_comparison(self):
        q = 1 / 16
        s = solve([q])
        _, g = dense(q)
        check(s.macroscopic[0], 1 / g[0, 0])
        with np.testing.assert_raises(AssertionError):
            check(s.head[0], 1 / g[0, 0])

    def test_nested_complex_momentum(self):
        q = np.empty(1, dtype=object)
        q[0] = np.array(np.complex128(1j), dtype=object)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with np.testing.assert_raises(ValueError):
                solve(q)
        check(solve(np.array([0.0, 1 / 16], dtype=object)).head, [2.25, 2.2578277587890625])

    def test_reject_invalid_momenta(self):
        hidden = np.array([0.1, np.complex128(1j)], dtype=object)
        for q in ([np.nan], [np.inf], [-np.inf], [Decimal("NaN")], ["invalid"], [1j], hidden, [], [[0.1]], 0.1):
            with self.subTest(q=q), np.testing.assert_raises(ValueError):
                solve(q)
