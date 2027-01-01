"""CPU arithmetic checks and the signed GW cancellation regression."""

import json
import unittest
from itertools import groupby

import numpy as np
from pin import ATOL_HA, pins
from precision import ordered_sigma


class TestPrecision(unittest.TestCase):
    def test_signed_cancellation(self):
        rejected = set()
        seen = set()
        for _, rows in groupby(pins(), key=lambda p: len(p["energies_Ha"])):
            batch = list(rows)
            w = np.array([p["omega_Ha"] for p in batch])
            e = np.array([p["energies_Ha"] for p in batch])
            r = np.array([p["residues_Ha2"] for p in batch])
            e.setflags(write=False)
            r.setflags(write=False)
            fp32 = ordered_sigma(w, e, r, dtype=np.float32)
            mixed = ordered_sigma(w, e, r, dtype=np.float32, accumulator=np.float64)
            fp64 = ordered_sigma(w, e, r)
            assert fp32.dtype == np.float32
            assert mixed.dtype == fp64.dtype == np.float64
            for pin, single, wide, double in zip(batch, fp32, mixed, fp64, strict=True):
                name = pin["case"]
                seen.add(name)
                exact = pin["analytic_Ha"]
                values = np.array([single, wide, double], dtype=np.float64)
                errors = np.abs(values - exact)
                with self.subTest(case=name):
                    lost = name.endswith("small-middle") or name == "input-rounding"
                    expected = [0 if lost else exact, 0 if name == "input-rounding" else exact, exact]
                    np.testing.assert_allclose(values, expected, atol=ATOL_HA, rtol=0)
                    if lost:
                        assert single == 0
                        assert errors[0] > 1e-8
                        with np.testing.assert_raises(AssertionError):
                            np.testing.assert_allclose(single, exact, atol=ATOL_HA, rtol=0)
                        rejected.add(name)
                    for mode, value, error in zip(("fp32", "mixed", "fp64"), values, errors, strict=True):
                        pin[mode + "_Ha"] = float(value)
                        pin[mode + "_error_Ha"] = float(error)
                    print(json.dumps(pin, allow_nan=False))
        assert len(seen) == 10
        assert rejected == {"positive-small-middle", "negative-small-middle", "input-rounding"}

    def test_round_before_accumulation(self):
        # 1 + 2^-24 is a tie in FP32. The other row rounds the quotient 1/3.
        values = ordered_sigma([1, 2], [[-(2.0**-24)], [-1]], [[1], [1]], dtype=np.float32, accumulator=np.float64)
        np.testing.assert_array_equal(values, [1.0, float(np.float32(1 / 3))])

    def test_direct_fp32_rounding(self):
        # Just above the midpoint rounds up. An FP64 intermediate can tie and round down.
        x = np.nextafter(np.longdouble(1) + 2.0**-24, np.longdouble(2))
        upper = 1 + 2.0**-23
        with self.subTest("residual"):
            assert ordered_sigma(0, [-1, 1], [x, 1], dtype=np.float32) == 2.0**-23
        for w, e in ((upper, x), (x, upper)):
            with self.subTest(w=w, e=e), np.testing.assert_raises(ValueError):
                ordered_sigma(w, [e], [1], dtype=np.float32)

    def test_integer_midpoint(self):
        # Consecutive integers here differ by one FP32 spacing after rounding.
        midpoint = 2**55 + 2**31
        assert ordered_sigma(midpoint + 1, [midpoint], [1], dtype=np.float32) == 2.0**-32

    def test_mixed_integer_rounding(self):
        # x lies one integer above the FP32 midpoint, but FP64 rounds it to the tie.
        base = 2**55
        upper = base + 2**32
        for integer in (int, np.int64, np.uint64):
            x = integer(base + 2**31 + 1)
            with self.subTest(integer=integer, field="residues"):
                assert ordered_sigma(0, [-base, base], [x, float(base)], dtype=np.float32) == 2.0**-23
            for zero in (0, 0.0):
                with self.subTest(integer=integer, zero=zero, field="energies"), np.testing.assert_raises(ValueError):
                    ordered_sigma(upper, [x, zero], [1, 0], dtype=np.float32)
                with self.subTest(integer=integer, zero=zero, field="frequency"), np.testing.assert_raises(ValueError):
                    ordered_sigma([x, zero], [[upper], [0]], [[1], [0]], dtype=np.float32)

    def test_long_ordered_sum(self):
        # Repeating (1 + δ) - 1 resets the FP32 running sum after each triplet.
        e = [-1, -4, 1] * 43
        r = [1, 2.0**-24, 1] * 43
        assert ordered_sigma(0, e, r, dtype=np.float32) == 0
        assert ordered_sigma(0, e, r) == 43 * 2.0**-26

    def test_inactive_poles(self):
        np.testing.assert_array_equal(ordered_sigma(1, [[1, 1], [1, 3]], [[0, 0], [0, 1]]), [0.0, -0.5])
        assert ordered_sigma(0, [1e100, -2], [0, 1], dtype=np.float32) == 0.5
        assert ordered_sigma(1e100, [-1e100], [0], dtype=np.float32) == 0

    def test_active_pole_guard(self):
        with np.testing.assert_raises(ValueError):
            ordered_sigma(0, [1e-12], [1])
        with np.testing.assert_raises(ValueError):
            ordered_sigma(1, [1 + 2.0**-26], [1], dtype=np.float32)

        midpoint = 1 + 2.0**-24
        with np.testing.assert_raises(ValueError):
            ordered_sigma(midpoint + 2.0**-42, [midpoint], [1], dtype=np.float32)
        with np.testing.assert_raises(ValueError):
            ordered_sigma(2**14, [np.longdouble(2**14) + 2.0**-39], [1])

    def test_invalid_input(self):
        for w, e, r in (
            (1j, [1], [1]),
            (0, [1j], [1]),
            (0, [1], [1j]),
            (np.nan, [1], [1]),
            (0, [1], [-1]),
            (0, [np.inf], [1]),
            (0, [1], [np.nan]),
            (0, [1], [1, 2]),
            (0, [], []),
        ):
            with self.subTest(w=w, e=e, r=r), np.testing.assert_raises(ValueError):
                ordered_sigma(w, e, r)
        with np.testing.assert_raises(ValueError):
            ordered_sigma(0, [1], [1], accumulator=np.float32)
        with np.testing.assert_raises(FloatingPointError):
            ordered_sigma(0, [0.5], [np.finfo(np.float32).max], dtype=np.float32)
