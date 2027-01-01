"""Dense spin-sector checks against angular momentum and the isolated Decimal pin."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triangle

FIELDS = np.array([0, 0.5, -0.5, 1.4, -1.4, 1.49, -1.49, 1.5, -1.5, 1.51, -1.51, 1.6, -1.6, 2, -2])
TEMPERATURES = np.array([0.001, 0.02, 0.25, 1, 5])


def check_observables(actual, expected):
    np.testing.assert_equal(np.isfinite(actual).all(), True)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=False)


class Magnetocaloric(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        output = subprocess.check_output([sys.executable, "-B", Path(__file__).with_name("pin.py")], text=True)
        lines = output.splitlines()
        np.testing.assert_equal(len(lines), 75)
        cls.pins = {}
        for line in lines:
            row = json.loads(line)
            cls.pins[row["h"], row["T"]] = row["M"], row["C_h"], row["S"]

    def test_exchange_sectors(self):
        for up, dimension in enumerate((1, 3, 3, 1)):
            block = triangle._exchange_block(up)
            np.testing.assert_equal(block.shape, (dimension, dimension))
            np.testing.assert_array_equal(block, block.T)
            expected = [-0.75] * (dimension - 1) + [0.75]
            np.testing.assert_allclose(np.linalg.eigvalsh(block), expected, rtol=0, atol=1e-13)

    def test_crossing(self):
        exchange, m = triangle._SPECTRUM
        np.testing.assert_array_equal(m, [-1.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 1.5])
        crossing = (exchange[m == 1.5].min() - exchange[m == 0.5].min()) / (1.5 - 0.5)
        np.testing.assert_allclose(crossing, 1.5, rtol=0, atol=1e-13)

    def test_grid_against_multiplets(self):
        expected = [[self.pins[h, t] for t in TEMPERATURES] for h in FIELDS]
        actual = np.stack(triangle.thermodynamics(FIELDS[:, None], TEMPERATURES), axis=-1)
        check_observables(actual, expected)

    def test_field_reversal(self):
        moment, heat, entropy = triangle.thermodynamics(FIELDS[:, None], TEMPERATURES)
        check_observables(triangle.thermodynamics(-FIELDS[:, None], TEMPERATURES), (-moment, heat, entropy))

    def test_low_temperature_limits(self):
        for temp in (0.001, 1e-18):
            with self.subTest(temperature=temp):
                actual = triangle.thermodynamics([0, 0.5, 1.5, 2], temp)
                check_observables(actual, ([0, 0.5, 5 / 6, 1.5], np.zeros(4), np.log([4, 2, 3, 1])))

    def test_heat_on_both_sides(self):
        _, heat, _ = triangle.thermodynamics([1.49, 1.51], 0.02)
        np.testing.assert_allclose(heat, [0.044637214749768776, 0.061920701576486985], rtol=0, atol=1e-12)

    def test_missing_doublet_rejected(self):
        exchange, m = triangle._SPECTRUM
        keep = np.ones(len(m), dtype=bool)
        for projection in (-0.5, 0.5):
            sector = np.flatnonzero(m == projection)
            keep[sector[exchange[sector].argmin()]] = False
        expected = self.pins[1.5, 0.001]
        with patch.object(triangle, "_SPECTRUM", (exchange[keep], m[keep])):
            corrupted = triangle.thermodynamics(1.5, 0.001)
        check_observables(corrupted, (1, 0, np.log(2)))
        with np.testing.assert_raises(AssertionError):
            check_observables(corrupted, expected)
        np.testing.assert_array_less([0.1, 0.3], np.abs(np.subtract(corrupted, expected))[[0, 2]])

    def test_invalid_temperature(self):
        for temp in (0, -1, np.inf, -np.inf, np.nan):
            with self.subTest(temperature=temp), np.testing.assert_raises_regex(ValueError, "temperature"):
                triangle.thermodynamics(1.5, [1, temp])

    def test_invalid_field(self):
        for field in (np.nan, np.inf, -np.inf):
            with self.subTest(field=field), np.testing.assert_raises_regex(ValueError, "field"):
                triangle.thermodynamics(field, 1)

    def test_complex_inputs(self):
        for value in (
            1 + 0j,
            np.array([complex(0.01, np.nan)]),
            np.array([1, np.complex128(1.5 + 2j)], dtype=object),
            np.array([[1, np.complex64(1.5 + 0j)]], dtype=object),
            np.array(1 + 0j, dtype=object),
        ):
            with self.subTest(field=value), np.testing.assert_raises_regex(ValueError, "field"):
                triangle.thermodynamics(value, 1)
            with self.subTest(temperature=value), np.testing.assert_raises_regex(ValueError, "temperature"):
                triangle.thermodynamics(1.5, value)

    def test_real_object_arrays(self):
        fields = np.array([0, 1.5], dtype=object)
        temperatures = np.array([1, 0.02], dtype=object)
        actual = np.stack(triangle.thermodynamics(fields, temperatures), axis=-1)
        check_observables(actual, [self.pins[0, 1], self.pins[1.5, 0.02]])

    def test_resolved_zeeman_gaps(self):
        # The two doublet projections have relative weights 1 and exp(-1).
        tiny = np.finfo(float).smallest_subnormal
        moment, _, _ = triangle.thermodynamics(tiny, tiny)
        np.testing.assert_allclose(moment, 0.5 * np.tanh(0.5), rtol=0, atol=1e-12)
        # One float step above the crossing the ground state outweighs
        # each of the two nearby states by exp(1) at T = h - 1.5.
        h = np.nextafter(1.5, 2)
        moment, _, _ = triangle.thermodynamics([h, -h], h - 1.5)
        expected = 0.5 + np.e / (np.e + 2)
        np.testing.assert_allclose(moment, [expected, -expected], rtol=0, atol=1e-12)

    def test_extreme_finite_inputs(self):
        maximum = np.finfo(float).max
        tiny = np.finfo(float).smallest_subnormal
        check_observables(triangle.thermodynamics(maximum, tiny), (1.5, 0, 0))
