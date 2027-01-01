"""Independent pins and raw-total negative control for the angular scan."""

import unittest

import numpy as np
from constrained_energy import Measurement, measure, scan
from numpy.testing import assert_allclose, assert_equal, assert_raises

# From the ten JSON lines emitted at the worktree root by
# source <(grep '^py=' qc_research/check.sh)
# "$py" -B qc_research/r98-mag-constrained-energy/pin.py
# Each row holds theta, scale, physical and penalty triples (value, slope,
# curvature), then the total energy. The scan must reproduce both signed biases.
PINS = (
    (
        -1,
        1,
        (-0.8104534588022096, -1.2622064772118446, 0.8104534588022096),
        (0.7578125, -1.0625, 0.75),
        -0.05264095880220965,
    ),
    (
        -1,
        3,
        (-0.8104534588022096, -1.2622064772118446, 0.8104534588022096),
        (2.2734375, -3.1875, 2.25),
        1.4629840411977904,
    ),
    (
        -0.5,
        1,
        (-1.3163738428355591, -0.7191383079063045, 1.3163738428355591),
        (0.3203125, -0.6875, 0.75),
        -0.9960613428355591,
    ),
    (
        -0.5,
        3,
        (-1.3163738428355591, -0.7191383079063045, 1.3163738428355591),
        (0.9609375, -2.0625, 2.25),
        -0.35543634283555914,
    ),
    (0, 1, (-1.5, 0.0, 1.5), (0.0703125, -0.3125, 0.75), -1.4296875),
    (0, 3, (-1.5, 0.0, 1.5), (0.2109375, -0.9375, 2.25), -1.2890625),
    (
        0.5,
        1,
        (-1.3163738428355591, 0.7191383079063045, 1.3163738428355591),
        (0.0078125, 0.0625, 0.75),
        -1.3085613428355591,
    ),
    (
        0.5,
        3,
        (-1.3163738428355591, 0.7191383079063045, 1.3163738428355591),
        (0.0234375, 0.1875, 2.25),
        -1.2929363428355591,
    ),
    (
        1,
        1,
        (-0.8104534588022096, 1.2622064772118446, 0.8104534588022096),
        (0.1328125, 0.4375, 0.75),
        -0.6776409588022096,
    ),
    (
        1,
        3,
        (-0.8104534588022096, 1.2622064772118446, 0.8104534588022096),
        (0.3984375, 1.3125, 2.25),
        -0.41201595880220965,
    ),
)
TOLERANCES = (1e-13, 1e-10, 1e-9)


class ConstrainedEnergyTest(unittest.TestCase):
    def test_measure_restoring_fields(self):
        # At theta = 0, each signed field equals stiffness times target.
        sample = measure(0, 3)
        assert_equal(sample.stiffnesses, (6, 3))
        assert_equal(sample.fields, (1.5, -0.375))

    def test_measure_rejects_invalid_inputs(self):
        for angle, scale in ((float("nan"), 1), (0, 0), (0, -1), (0, float("inf"))):
            with self.subTest(angle=angle, scale=scale), assert_raises(ValueError):
                measure(angle, scale)

    def test_scan_analytic_energies_and_derivatives(self):
        cases = list(PINS)
        for theta, scale, *expected in PINS:
            cases.append((np.float32(theta), scale, *expected))
            cases.append((theta, np.uint8(scale), *expected))

        for theta, scale, physical, penalty, total in cases:
            with self.subTest(theta=theta, scale=scale):
                corrected, raw = scan(theta, scale)
                sample = measure(theta, scale)
                assert_allclose(sample.total, total, rtol=0, atol=1e-13)
                assert_allclose(sample.penalty, penalty[0], rtol=0, atol=1e-13)
                assert_allclose(raw.value, total, rtol=0, atol=1e-13)
                for actual, expected, tol in zip(corrected, physical, TOLERANCES, strict=True):
                    assert_allclose(actual, expected, rtol=0, atol=tol)
                assert_allclose(raw.slope - corrected.slope, penalty[1], rtol=0, atol=1e-10)
                assert_allclose(raw.curvature - corrected.curvature, penalty[2], rtol=0, atol=1e-9)

    def test_scan_offsets_across_float32_spacing_change(self):
        # The right offsets round up in float32 while the left ones stay exact.
        theta = np.nextafter(np.float32(0.5), np.float32(0))
        angles = []

        def sampler(angle, scale):
            angles.append(float(angle))
            return measure(angle, scale)

        scan(theta, 3, sampler)
        expected = [float(theta) + i / 256 for i in (-2, -1, 0, 1, 2)]
        assert_equal(angles, expected)

    def test_scan_independent_of_stiffness(self):
        for theta in (-1, -0.5, 0, 0.5, 1):
            with self.subTest(theta=theta):
                weak, _ = scan(theta, 1)
                strong, _ = scan(theta, 3)
                for a, b, tol in zip(weak, strong, TOLERANCES, strict=True):
                    assert_allclose(a, b, rtol=0, atol=tol)

    def test_raw_total_bias_at_alignment(self):
        # E'(0) = 0 and E''(0) = J for a single exchange bond.
        _, raw = scan(0, 1)
        assert abs(raw.slope) > 0.3
        assert abs(raw.curvature - 1.5) > 0.7

    def test_scan_uses_measured_fields_at_each_angle(self):
        # An independent sampler with constant physical energy and P = theta^2.
        def sampler(theta, scale):
            return Measurement(4 + theta**2, (-2 * theta, 0), (2, 1))

        corrected, raw = scan(0.5, 1, sampler)
        assert_equal(corrected, (4, 0, 0))
        assert_equal(raw, (4.25, 1, 2))
