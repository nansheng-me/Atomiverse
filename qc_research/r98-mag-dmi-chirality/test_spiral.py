"""Absolute comparisons to exact directed-bond energies and signed D."""

import unittest
from fractions import Fraction
from itertools import product
from math import atan2, cos, inf, nan, pi, sin, tau, ulp

from numpy.testing import assert_allclose, assert_raises
from pin import pins
from spiral import extract_dmi, spiral_energy

ENERGY_ATOL = 1e-12  # meV
D_ATOL = 1e-12  # meV per bond


class SpiralTests(unittest.TestCase):
    def test_exact_grid(self):
        rows = list(pins())
        pitches = ((0, 1), (Fraction(3, 5), Fraction(4, 5)), (Fraction(-5, 13), Fraction(12, 13)))
        expected = set(product((3, 7), (-0.375, 0, 0.375), pitches))
        assert {(b, d, (c, s)) for b, d, c, s, _, _ in rows} == expected
        assert len(rows) == len(expected)
        assert [(p, m) for b, d, _, _, p, m in rows if b == 7 and d == 0.375] == [
            (Fraction(21, 8), Fraction(-21, 8)),
            (Fraction(-42, 5), Fraction(-63, 5)),
            (Fraction(119, 13), Fraction(56, 13)),
        ]

    def test_cartesian_totals_and_inversion(self):
        for bonds, dmi, c, s, ccw, cw in pins():
            q = atan2(s, c)
            for phase in (0.0, 0.37, -2.1):
                with self.subTest(bonds=bonds, dmi=dmi, q=q, phase=phase):
                    plus = spiral_energy(bonds, 2.5, float(dmi), q, phase)
                    minus = spiral_energy(bonds, 2.5, float(dmi), -q, phase)
                    assert_allclose(plus, float(ccw), rtol=0, atol=ENERGY_ATOL)
                    assert_allclose(minus, float(cw), rtol=0, atol=ENERGY_ATOL)
                    recovered = extract_dmi(bonds, (q, plus), (-q, minus))
                    assert_allclose(recovered, float(dmi), rtol=0, atol=D_ATOL)

    def test_inversion_from_pins_in_either_order_with_independent_aliases(self):
        for bonds, dmi, c, s, ccw, cw in pins():
            q = atan2(s, c)
            for a, b in product((-tau, 0, tau), repeat=2):
                first, second = (q + a, float(ccw)), (-q + b, float(cw))
                with self.subTest(bonds=bonds, dmi=dmi, first=first, second=second):
                    assert_allclose(extract_dmi(bonds, first, second), float(dmi), rtol=0, atol=D_ATOL)
                    assert_allclose(extract_dmi(bonds, second, first), float(dmi), rtol=0, atol=D_ATOL)

    def test_reversed_endpoints_preserve_energies_and_reverse_d(self):
        for bonds, dmi, c, s, ccw, cw in pins():
            q = atan2(s, c)
            # Each reversed chain begins at the last spin of the original chain.
            plus = spiral_energy(bonds, 2.5, -float(dmi), q, 0.37 - bonds * q)
            minus = spiral_energy(bonds, 2.5, -float(dmi), -q, 0.37 + bonds * q)
            with self.subTest(bonds=bonds, dmi=dmi, q=q):
                assert_allclose(plus, float(cw), rtol=0, atol=ENERGY_ATOL)
                assert_allclose(minus, float(ccw), rtol=0, atol=ENERGY_ATOL)
                recovered = extract_dmi(bonds, (q, plus), (-q, minus))
                assert_allclose(recovered, -float(dmi), rtol=0, atol=D_ATOL)

    def test_energy_swap_alone_fails_signed_pin(self):
        for bonds, dmi, c, s, ccw, cw in pins():
            if dmi != 0.375:
                continue
            q = atan2(s, c)
            wrong = extract_dmi(bonds, (q, float(cw)), (-q, float(ccw)))
            with assert_raises(AssertionError):
                assert_allclose(wrong, float(dmi), rtol=0, atol=D_ATOL)
            assert_allclose(abs(wrong - float(dmi)), 0.75, rtol=0, atol=D_ATOL)

    def test_extreme_totals_in_either_order(self):
        # At ±π/2 a single bond has energy ±D. Always halving would lose the smallest D.
        for dmi in (1e308, ulp(0.0)):
            first, second = (pi / 2, dmi), (-pi / 2, -dmi)
            for a, b in ((first, second), (second, first)):
                with self.subTest(first=a):
                    assert extract_dmi(1, a, b) == dmi

    def test_near_cutoff_pair_in_either_order(self):
        # One bond with J = 0 and D = 1 has total energy sin(q).
        q = 2e-8
        r = -q + 9e-13
        first, second = (q, sin(q)), (r, sin(r))
        for a, b in ((first, second), (second, first)):
            with self.subTest(first=a):
                assert_allclose(extract_dmi(1, a, b), 1, rtol=0, atol=D_ATOL)

    def test_large_twist_preserves_chirality(self):
        q = 1e17
        energy = sin(q)
        with self.subTest(observable="energy"):
            assert_allclose(spiral_energy(1, 0, 1, q), energy, rtol=0, atol=ENERGY_ATOL)
        for opposite in (-q, -atan2(energy, cos(q))):
            with self.subTest(opposite=opposite):
                recovered = extract_dmi(1, (q, energy), (opposite, -energy))
                assert_allclose(recovered, 1, rtol=0, atol=D_ATOL)

    def test_ill_conditioned_twists(self):
        for q in (0, pi, -pi, tau, -tau, 3 * pi, 1e-8, pi - 5e-9):
            with self.subTest(q=q), assert_raises(ValueError):
                extract_dmi(7, (q, 0), (-q, 0))
        assert extract_dmi(7, (2e-8, 0), (-2e-8, 0)) == 0

    def test_wrapped_pairing_tolerance(self):
        assert extract_dmi(7, (1, 0), (tau - 1 + 5e-13, 0)) == 0
        for other in (1, -0.8, tau - 1 + 2e-12):
            with self.subTest(other=other), assert_raises(ValueError):
                extract_dmi(7, (1, 0), (other, 0))

    def test_pairing_boundary_in_either_order(self):
        # Absolute gaps from the nearest full turn for the represented angles.
        # For the wrapped cases, 2π = 6.283185307179586476925286766559... rad.
        for q, r, accepted in (
            (0.6, -0.599999999999, True),  # 9.99977878e-13 rad
            (0.6875, -0.6875000000010001, False),  # 1.00008890e-12 rad
            (3.1, 3.1831853071785865, True),  # 9.99889741e-13 rad
            (0.6, 5.683185307180587, False),  # 1.00017704e-12 rad
            (1e17, 8.941674044275267, False),  # 1.00000620e-12 rad
            (1e23, -5.953173775697195, True),  # 9.99955527e-13 rad
        ):
            for a, b in ((q, r), (r, q)):
                with self.subTest(first=a, second=b):
                    first, second = (a, sin(a)), (b, sin(b))
                    if accepted:
                        assert_allclose(extract_dmi(1, first, second), 1, rtol=0, atol=D_ATOL)
                    else:
                        with assert_raises(ValueError):
                            extract_dmi(1, first, second)

    def test_invalid_bond_count(self):
        for bonds in (0, -1, 1.5, True):
            with assert_raises(ValueError):
                spiral_energy(bonds, 2.5, 0.375, 1)
            with assert_raises(ValueError):
                extract_dmi(bonds, (1, 0), (-1, 0))

    def test_nonfinite_inputs(self):
        for bad, index in product((inf, -inf, nan), range(4)):
            args = [2.5, 0.375, 1, 0]
            args[index] = bad
            with assert_raises(ValueError):
                spiral_energy(7, *args)
            pair = [1, 0, -1, 0]
            pair[index] = bad
            with assert_raises(ValueError):
                extract_dmi(7, tuple(pair[:2]), tuple(pair[2:]))
