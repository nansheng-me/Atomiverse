"""CPU unit checks and regression for overflow after finite singles gaps."""

import unittest
from unittest.mock import patch

import numpy as np
from cc_finite import update_amps
from pin import ATOL, cases, denominators, quotients


class TestUpdateAmps(unittest.TestCase):
    def test_accepted_amplitudes(self):
        inputs = dict(cases())
        for name in ("one_pair", "unequal", "boundary"):
            with self.subTest(name=name):
                args = inputs[name]
                original = [array.copy() for array in args]
                d1, d2 = denominators(*args[:2])
                expected = quotients(args[2], d1), quotients(args[3], d2)
                with patch.object(np, "divide", wraps=np.divide) as divide:
                    actual = update_amps(*args)
                    divide.assert_called()
                for result, reference in zip(actual, expected, strict=True):
                    assert result.shape == reference.shape
                    assert result.dtype == np.float64
                    assert np.isfinite(result).all()
                    np.testing.assert_allclose(result, reference, atol=ATOL, rtol=0, equal_nan=False)
                    if name == "boundary":
                        np.testing.assert_array_equal(result, -1.0)
                    assert not any(np.shares_memory(result, array) for array in args)
                for array, snapshot in zip(args, original, strict=True):
                    np.testing.assert_array_equal(array, snapshot)

    def check_rejected(self, args, message):
        original = [array.copy() for array in args]
        with np.errstate(all="raise"), patch.object(np, "divide", wraps=np.divide) as divide:
            try:
                with np.testing.assert_raises_regex(ValueError, message):
                    update_amps(*args)
            finally:
                divide.assert_not_called()
                for array, snapshot in zip(args, original, strict=True):
                    np.testing.assert_array_equal(array, snapshot)

    def test_singles_rejection(self):
        inputs = dict(cases())
        for name in ("nan", "positive_infinity", "negative_infinity", "subtraction_overflow", "zero", "inverted"):
            with self.subTest(name=name):
                args = inputs[name]
                with np.testing.assert_raises_regex(ValueError, "^singles$"):
                    denominators(*args[:2])
                reason = "must be negative" if name in ("zero", "inverted") else "is nonfinite"
                self.check_rejected(args, f"^singles denominator {reason}$")

    def test_doubles_overflow_before_singles_division(self):
        inputs = dict(cases())
        for name in ("doubles_overflow", "late_overflow"):
            with self.subTest(name=name):
                args = inputs[name]
                with np.testing.assert_raises_regex(ValueError, "^doubles$"):
                    denominators(*args[:2])
                self.check_rejected(args, "^doubles denominator is nonfinite$")

    def test_invalid_inputs(self):
        args = dict(cases())["unequal"]
        for index, array in enumerate(args):
            with self.subTest(complex_input=index):
                self.check_rejected((*args[:index], array + 1j, *args[index + 1 :]), "must be real")
            if index < 2:
                for invalid in (np.array([]), array[None, :]):
                    with self.subTest(energy=index, shape=invalid.shape):
                        self.check_rejected((*args[:index], invalid, *args[index + 1 :]), "nonempty vectors")
            else:
                with self.subTest(numerator=index, invalid="shape"):
                    self.check_rejected((*args[:index], array[:1], *args[index + 1 :]), "expected n1")
                for bad in (np.inf, -np.inf, np.nan):
                    invalid = array.copy()
                    invalid.flat[-1] = bad
                    with self.subTest(numerator=index, invalid=bad):
                        self.check_rejected((*args[:index], invalid, *args[index + 1 :]), "numerators must be finite")

    def test_quotient_overflow(self):
        with np.testing.assert_raises_regex(FloatingPointError, "overflow"):
            update_amps([-0.25], [0.0], [[np.finfo(float).max]], [[[[1.0]]]])
