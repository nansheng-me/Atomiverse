"""One-flip excitations of an open spin-1/2 ferromagnet."""

import unittest
from bisect import bisect_left
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import partial
from itertools import pairwise
from math import frexp, fsum, ldexp, ulp
from sys import float_info

import numpy as np
from pin import finite_spin_block
from scipy.linalg import eigvalsh_tridiagonal

ATOL = 1e-12
assert_close = partial(np.testing.assert_allclose, atol=ATOL, rtol=0, equal_nan=False)

# pin.py main(), NumPy 2.6.0. Each bond list maps to E_F and all excitation energies.
PINS = {
    (1.0,): (-0.25, [0.0, 1.0]),
    (0.5, 1.5, 0.5, 1.5, 0.5): (
        -1.125,
        [
            -2.8025934696645635e-17,
            0.09861218113400268,
            0.33856217223385243,
            0.5,
            1.6614378277661477,
            1.9013878188659972,
        ],
    ),
    (1.5, 0.5, 1.5, 0.5, 1.5): (
        -1.375,
        [
            3.954974091123026e-17,
            0.09861218113400264,
            0.3385621722338524,
            1.4999999999999998,
            1.6614378277661477,
            1.9013878188659972,
        ],
    ),
    (0.5, 1.5, 0.5, 1.5): (
        -1.0,
        [9.043600545614055e-17, 0.13925533815735733, 0.4328857019000536, 1.5671142980999464, 1.8607446618426422],
    ),
}


def _refine_near_overflow(exchange, energies, exponent):
    """Round levels near float64 overflow by bisecting exact Sturm counts."""
    limit = ldexp(float_info.max, -exponent)
    near = np.flatnonzero(np.abs(energies - limit) <= np.sqrt(float_info.epsilon))
    if not near.size:
        return

    # Work with 2 * denominator * K so all entries and half-ulp shifts are integers.
    denominator = max(j.as_integer_ratio()[1] for j in exchange)
    bonds = [0, *(int(Fraction(j) * denominator) for j in exchange), 0]
    step = int(ulp(float_info.max)) * denominator

    def count_rounded(k):
        # Sign changes of the leading minors count levels below the midpoint
        # between k and k + 1 units of the top float64 spacing. Skip zero minors.
        shift = (2 * k + 1) * step
        previous, minor = 0, 1
        negative = False
        count = 0
        for left, right in pairwise(bonds):
            previous, minor = minor, (left + right - shift) * minor - left * left * previous
            if minor:
                count += (minor < 0) != negative
                negative = minor < 0
        # A zero final determinant is a midpoint tie. Round to even.
        return count + (minor == 0 and k % 2 == 0)

    # A search past the final finite mantissa leaves ldexp to signal overflow.
    for index in near:
        units = bisect_left(range(1 << float_info.mant_dig), index + 1, key=count_rounded)
        energies[index] = units * ulp(limit)


def magnons(bonds):
    """Return E_F, diagonal, off-diagonal and sorted energies relative to E_F.

    Refine levels near the float64 limit before rescaling. Actual overflow
    follows NumPy's floating-point error policy.
    """
    exchange = np.asarray(bonds)
    if exchange.ndim != 1 or exchange.size == 0:
        raise ValueError("Expected a nonempty vector of real exchange strengths")
    # NumPy stores Python integers beyond uint64 in object arrays.
    numeric = exchange.dtype.kind in "iuf"
    if exchange.dtype.kind == "O":
        numeric = all(
            type(j) in (int, float) or (isinstance(j, np.generic) and j.dtype.kind in "iuf") for j in exchange
        )
    if not numeric:
        raise ValueError("Expected integer or floating-point exchange strengths")
    try:
        with np.errstate(over="raise"):
            exchange = np.asarray_chkfinite(exchange, dtype=np.float64)
    except (OverflowError, FloatingPointError) as exc:
        raise ValueError("Exchange strengths must fit in float64") from exc
    if np.any(exchange <= 0):
        raise ValueError("Exchange strengths must be positive")

    # Divide after summation to retain subnormal bonds whenever the total fits.
    try:
        ground = -0.25 * fsum(exchange)
    except OverflowError:
        ground = -fsum(0.25 * exchange)

    # Scale up before halving tiny bonds. Scale down only the solver inputs
    # so a large bond cannot erase a small one from the returned matrix.
    _, exponent = frexp(exchange.max())
    up = max(0, -exponent)
    down = max(0, exponent)
    off_diagonal = -np.ldexp(exchange, up - 1)
    diagonal = np.zeros(exchange.size + 1)
    diagonal[:-1] -= off_diagonal
    diagonal[1:] -= off_diagonal
    energies = eigvalsh_tridiagonal(np.ldexp(diagonal, -down), np.ldexp(off_diagonal, -down), lapack_driver="sterf")
    # The spectrum is bounded by twice the largest exchange.
    if exponent >= float_info.max_exp - 1:
        _refine_near_overflow(exchange, energies, exponent)
    return ground, np.ldexp(diagonal, -up), np.ldexp(off_diagonal, -up), np.ldexp(energies, exponent)


class TestMagnons(unittest.TestCase):
    def test_open_chains(self):
        for bonds, (expected_ground, expected_energies) in PINS.items():
            with self.subTest(bonds=bonds):
                ground, diagonal, off, energies = magnons(bonds)
                block = np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)
                # The dense projection also checks exact decoupling from other sectors.
                reference, projected, spectrum = finite_spin_block(bonds)
                assert_close(reference, expected_ground)
                assert_close(ground, expected_ground)
                assert np.isfinite(block).all()
                assert np.isfinite(energies).all()
                assert_close(block, projected)
                assert_close(block.sum(axis=1), 0.0)
                assert_close(spectrum, expected_energies)
                assert_close(energies, expected_energies)
                assert np.count_nonzero(np.abs(energies) <= ATOL) == 1

    def test_ground_energy_with_large_exchanges(self):
        bonds = (4e307, 6e307, 4e307, 6e307)
        reference, _, _ = finite_spin_block(bonds)
        with np.errstate(over="raise"):
            ground, _, _, energies = magnons(bonds)
        assert ground == reference == -5e307
        assert np.isfinite(energies).all()

    def test_ground_energy_with_subnormal_exchanges(self):
        # Four equal bonds give E_F = -J even when each J/4 rounds to zero.
        bond = 2 * np.finfo(np.float64).smallest_subnormal
        ground, _, _, _ = magnons((bond,) * 4)
        assert ground == -bond

    def test_ground_energy_near_overflow(self):
        for factor in (1, 4):
            bonds = (2.3653857037662047e306 * factor, 2.3653857037662044e306 * factor) * 38
            # Sum the exact binary input values before rounding E_F to float64.
            reference = float(-sum(map(Fraction, bonds)) / 4)
            with self.subTest(factor=factor), np.errstate(over="raise"):
                ground, _, _, energies = magnons(bonds)
                assert ground == reference
                assert np.isfinite(energies).all()

    def test_three_site_excitation_near_overflow(self):
        bonds = (1.3482698511467367e308, 1.0272532199213233e308)
        # The nonzero roots satisfy E² - (a + b)E + 3ab/4 = 0.
        with localcontext(prec=100):
            a, b = map(Decimal, bonds)
            top = (a + b + (a * a - a * b + b * b).sqrt()) / 2
        limit = np.finfo(np.float64).max
        assert top < Decimal(limit)
        with np.errstate(over="raise"):
            energies = magnons(bonds)[3]
        assert energies[-1] == float(top) == limit

        # Increasing the second exchange by one float makes the top level overflow.
        with np.errstate(over="raise"), np.testing.assert_raises(FloatingPointError):
            magnons((bonds[0], np.nextafter(bonds[1], np.inf)))

    def test_dimer_at_float64_limits(self):
        limits = np.finfo(np.float64)
        for bond in (limits.max, limits.smallest_subnormal):
            with self.subTest(bond=bond):
                ground, diagonal, off, energies = magnons((bond,))
                assert ground == -bond / 4
                np.testing.assert_array_equal(diagonal, [bond / 2, bond / 2])
                np.testing.assert_array_equal(off, [-bond / 2])
                np.testing.assert_array_equal(energies, [0.0, bond])

    def test_large_integer_exchange(self):
        bond = 2**65
        for actual, expected in zip(magnons((bond,)), magnons((float(bond),)), strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_bulk_endpoints_lift_zero_mode(self):
        bonds = (0.5, 1.5, 0.5, 1.5, 0.5)
        _, diagonal, off, _ = magnons(bonds)
        diagonal[[0, -1]] = 1.0
        row_sums = diagonal.copy()
        row_sums[:-1] += off
        row_sums[1:] += off
        assert_close(row_sums, [0.75, 0.0, 0.0, 0.0, 0.0, 0.75])
        wrong = eigvalsh_tridiagonal(diagonal, off, lapack_driver="sterf")
        assert np.isfinite(wrong).all()
        assert wrong[0] > 0.05
        assert not np.allclose(wrong, PINS[bonds][1], atol=ATOL, rtol=0)

    def test_invalid_exchange(self):
        for bonds in (
            (),
            (0.0,),
            (-1.0,),
            (np.nan,),
            (np.inf,),
            ((1.0,),),
            np.array([1.0 + 2.0j]),
            np.array([complex(1, np.nan), 2 + 3j]),
            np.array([2**65, np.complex128(1 + 2j)], dtype=object),
            np.array([2**65, np.inf], dtype=object),
            np.array([2**65, np.nan], dtype=object),
            np.array([2**65, np.timedelta64(1, "D")], dtype=object),
            (2**1024,),
        ):
            with self.subTest(bonds=bonds), np.testing.assert_raises(ValueError):
                magnons(bonds)
