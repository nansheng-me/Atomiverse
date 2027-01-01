"""Bulk diagonal replay, long-wavelength regression and fault controls."""

import json
import math
import unittest
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
from coulomb3d import split_coulomb
from numpy.testing import assert_allclose, assert_raises, assert_raises_regex

PIN = json.loads(Path(__file__).with_name("reference.json").read_text())
G = np.array(PIN["G"])
CASES = PIN["cases"]


def check_split(case, result):
    index, head, regular = result
    assert index == PIN["index"]
    assert regular.shape == (len(G) - 1,)
    assert np.isfinite(regular).all()
    reference = np.delete(case["diagonal"], index)
    assert_allclose(regular, reference, rtol=2e-13, atol=2e-14, equal_nan=False)
    if case["head"] is None:
        assert head is None
        assert case["diagonal"][index] == 0
    else:
        assert np.isscalar(head) and math.isfinite(head)
        assert_allclose(head, case["head"], rtol=2e-13, atol=2e-14, equal_nan=False)


class SplitCoulomb(unittest.TestCase):
    def test_pyscf_diagonal(self):
        for name, case in CASES.items():
            with self.subTest(name=name):
                check_split(case, split_coulomb(case["q"], G))

    def test_long_wavelength_limit(self):
        index, _, gamma = split_coulomb(np.zeros(3), G)
        norms = np.linalg.norm(np.delete(G, index, axis=0), axis=1)
        for direction in ("axial", "oblique"):
            for exponent in (4, 8, 10, 12):
                q = CASES[f"{direction}_1e-{exponent}"]["q"]
                _, head, regular = split_coulomb(q, G)
                q2 = math.fsum(x * x for x in q)
                assert_allclose(q2 * head, 4 * math.pi, rtol=0, atol=5e-14, equal_nan=False)
                t = math.sqrt(q2) / norms
                assert (t < 1).all()
                bound = (2 * t + t**2) / (1 - t) ** 2
                assert (abs(regular / gamma - 1) <= bound + 2e-13).all()

    def test_row_order(self):
        case = CASES["minus"]
        order = [2, 0, 5, 1, 6, 4, 3]
        vectors = np.asfortranarray(G[order])
        vectors.setflags(write=False)
        index, head, regular = split_coulomb(case["q"], vectors)
        assert index == 6
        expected = np.array(case["diagonal"])[order]
        assert_allclose(np.insert(regular, index, head), expected, rtol=2e-13, atol=2e-14, equal_nan=False)

    def test_head_only(self):
        index, head, regular = split_coulomb([0, 0, 0], [[0, 0, 0]])
        assert index == 0 and head is None and regular.shape == (0,)

    def test_invalid_input(self):
        origin = np.zeros(3)
        for q, vectors in (
            (origin[:2], G),
            (origin[None, :], G),
            (origin, G[:, :2]),
            (origin, G[0]),
            (origin.astype(complex), G),
            (origin, G.astype(complex)),
            (["0", "0", "0"], G),
            ([0, np.nan, 0], G),
            (origin, [[0, 0, 0], [0, np.inf, 0]]),
            (origin, G[:0]),
            (origin, G[:3]),
            (origin, np.vstack([G, origin])),
        ):
            with self.subTest(q=q, vectors=vectors), assert_raises(ValueError):
                split_coulomb(q, vectors)

    def test_other_singularity(self):
        with assert_raises_regex(ValueError, "singular"):
            split_coulomb(-G[0], G)

    def test_conversion_cannot_create_gamma(self):
        tiny = np.finfo(np.longdouble).smallest_subnormal
        with assert_raises_regex(ValueError, "range"):
            split_coulomb([tiny, 0, 0], G)
        with assert_raises_regex(ValueError, "range"):
            split_coulomb([0, 0, 0], [[0, 0, 0], [tiny, 0, 0]])

    def test_float64_range(self):
        for value in (1e-200, 1e200):
            with assert_raises_regex(ValueError, "range"):
                split_coulomb([value, 0, 0], G)
            with assert_raises_regex(ValueError, "range"):
                split_coulomb([0, 0, 0], [[0, 0, 0], [0, value, 0]])
        # Squaring 2e154 overflows, but the multiplier still fits.
        _, head, regular = split_coulomb([2e154, 0, 0], [[0, 0, 0], [-2e154, 2e154, 0]])
        assert_allclose([head, regular[0]], math.pi * 1e-308, rtol=2e-13, atol=0, equal_nan=False)

    def test_symmetric_pair_at_float64_limit(self):
        q = np.array([7.131433531674211e-155, 2.545918742893034e-154, 0.0])
        # For G = -2q both norms are |q|. The analytic value rounds to float64 max.
        pi = Decimal("3.14159265358979323846264338328")
        expected = float(4 * pi / sum(Decimal(x) ** 2 for x in q))
        assert expected == np.finfo(float).max
        _, head, regular = split_coulomb(q, [[0, 0, 0], -2 * q])
        assert head == regular[0] == expected

        # One step toward zero makes the regular multiplier overflow.
        q[1] = np.nextafter(q[1], 0)
        with assert_raises_regex(ValueError, "range"):
            split_coulomb([0, 0, 0], [[0, 0, 0], q])

    def test_float64_rounding_boundaries(self):
        # Compare |q + G|² times each rounding midpoint with 100 decimal places of π.
        overflow = 2**1024 - 2**970
        zero = Fraction(1, 2**1075)
        pi_lower = Fraction(
            "3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679"
        )
        pi_upper = pi_lower + Fraction(1, 10**100)
        tiny = [2.6439129500762542e-154, 6.531274083039689e-170, 1.2578435974874177e-185]
        large = [2.2554209045058837e162, 5.19958356334393e146, 1.2154057800066762e131]
        # Move the last component of G toward zero until the result fits.
        tiny_xy = [-3.721935671259827e-170, -6.682411164987611e-186]
        large_xy = [2.346664118234949e146, 1.3092049869362808e131]
        z = -1.1212705175166641e-201
        z1 = math.nextafter(z, 0)
        w = 2.794256054152823e115
        origin = [0, 0, 0]
        for q, g in (
            ([2.502230115616445e-154, 1.429401909796799e-154, 0], [-2.7802556840182714e-155, 0, 0]),
            ([2.6439129500762535e-154, 3.917535893302654e-162, 0], origin),
            ([1.6628700757574722e-154, 2.192139632976225e-154, 0], [-1.8476334175083048e-155, 0, 0]),
            (tiny, [*tiny_xy, z]),
            (tiny, [*tiny_xy, z1]),
            (tiny, [*tiny_xy, math.nextafter(z1, 0)]),
            (large, [*large_xy, w]),
            (large, [*large_xy, math.nextafter(w, 0)]),
        ):
            with self.subTest(q=q, g=g):
                norm2 = sum((Fraction(x) + Fraction(y)) ** 2 for x, y in zip(q, g, strict=True))
                vectors = [origin] if g == origin else [origin, g]
                if norm2 * overflow < 4 * pi_lower or norm2 * zero > 4 * pi_upper:
                    with assert_raises_regex(ValueError, "range"):
                        split_coulomb(q, vectors)
                else:
                    assert norm2 * overflow > 4 * pi_upper
                    assert norm2 * zero < 4 * pi_lower
                    _, _, regular = split_coulomb(q, vectors)
                    if norm2 * (3 * zero) > 4 * pi_upper:
                        assert regular[0] == np.finfo(float).smallest_subnormal
                    else:
                        assert norm2 * (overflow - 2**971) < 4 * pi_lower
                        assert regular[0] == np.finfo(float).max

    def test_reject_omitted_finite_head(self):
        case = CASES["axial_1e-12"]
        result = split_coulomb(case["q"], G)
        check_split(case, result)
        index, _, regular = result
        with assert_raises(AssertionError):
            check_split(case, (index, 0.0, regular))

    def test_reject_unshifted_regular_terms(self):
        case = CASES["plus"]
        result = split_coulomb(case["q"], G)
        check_split(case, result)
        index, head, _ = result
        _, _, gamma = split_coulomb(np.zeros(3), G)
        with assert_raises(AssertionError):
            check_split(case, (index, head, gamma))
