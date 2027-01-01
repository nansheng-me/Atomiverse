"""Check the forward-walking limit against independent Gaussian integrals."""

import math
import unittest

from forward_walking import moments
from numpy.testing import assert_allclose, assert_raises

# PySCF 2.15.1, pin.py stdout lines 1–4: alpha, omega, mixed, pure, mixed - pure.
PINS = (
    (0.5, 1, 0.6666666666666666, 0.5, 0.16666666666666663),
    (1, 1, 0.5, 0.5, 0.0),
    (2, 1, 0.3333333333333333, 0.5, -0.16666666666666669),
    (0.75, 1.5, 0.4444444444444444, 0.3333333333333333, 0.1111111111111111),
)
ATOL = 1e-12


class ForwardWalkingTest(unittest.TestCase):
    def test_moments_match_gaussian_integrals(self):
        for alpha, omega, mixed, pure, bias in PINS:
            with self.subTest(alpha=alpha, omega=omega):
                result = moments(alpha, omega)
                assert_allclose(result, (mixed, pure, bias), atol=ATOL, rtol=0)
                if alpha == omega:
                    assert result[2] == 0.0
                else:
                    assert result[2] * (omega - alpha) > 0

    def test_equal_widths_preserve_scaled_moments(self):
        # For density exp(-a x²), the variance is 1/(2a).
        for a in (1e-307, 1e308):
            with self.subTest(a=a):
                mixed, pure, bias = moments(a, a)
                assert_allclose((a * mixed, a * pure), 0.5, atol=1e-15, rtol=0)
                assert bias == 0.0

    def test_omitting_descendant_weight_misses_pure_moment(self):
        for alpha, omega, _, pure, _ in PINS:
            if alpha == omega:
                continue
            with self.subTest(alpha=alpha, omega=omega):
                # Unit descendant weights leave the original mixed average.
                unweighted = moments(alpha, omega)[0]
                assert abs(unweighted - pure) > 0.1
                assert not math.isclose(unweighted, pure, abs_tol=ATOL, rel_tol=0)

    def test_rejects_non_normalizable_inputs(self):
        for invalid in (0, -1, math.inf, math.nan):
            for alpha, omega in ((invalid, 1), (1, invalid)):
                with self.subTest(alpha=alpha, omega=omega), assert_raises(ValueError):
                    moments(alpha, omega)
