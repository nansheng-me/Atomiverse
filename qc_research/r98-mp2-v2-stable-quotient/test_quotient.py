"""CPU checks against the directed Decimal pin and analytic binary64 limits."""

import math
import sys
import unittest
from itertools import product

import numpy as np
import pin
from quotient import stable_quotient


class TestStableQuotient(unittest.TestCase):
    def test_pinned_scalars(self):
        for name, triple in pin.cases():
            with self.subTest(case=name, inputs=triple), np.errstate(all="raise"):
                if name in ("nonfinite", "zero denominator"):
                    with np.testing.assert_raises(ValueError):
                        pin.reference([triple])
                    with np.testing.assert_raises(ValueError):
                        stable_quotient(*triple)
                    continue
                expected = pin.reference([triple])
                if math.isinf(expected):
                    with np.testing.assert_raises(OverflowError):
                        stable_quotient(*triple)
                    continue
                result = stable_quotient(*triple)
                assert result.shape == ()
                assert result.dtype == np.float64
                if name == "general":
                    np.testing.assert_array_max_ulp(result, expected, maxulp=2)
                else:
                    assert result.item().hex() == expected.hex()

    def test_strided_mixed_block(self):
        accepted = []
        for name, triple in pin.cases():
            if name in ("nonfinite", "zero denominator"):
                continue
            target = pin.reference([triple])
            if math.isfinite(target):
                accepted.append((triple, target, name != "general"))
        triples, targets, exact = zip(*accepted, strict=True)
        data = np.array(triples)[::-1]
        before = data.copy()
        expected = np.array(targets)[::-1]
        mask = np.array(exact)[::-1]
        with np.errstate(all="raise"):
            values = stable_quotient(*data.T)
        np.testing.assert_array_equal(data.view(np.uint64), before.view(np.uint64))
        np.testing.assert_array_equal(np.signbit(values), np.signbit(expected))
        np.testing.assert_array_max_ulp(values, expected, maxulp=2)
        np.testing.assert_array_equal(values[mask].view(np.uint64), expected[mask].view(np.uint64))

    def test_direct_range_extremes_and_broadcast_denominator(self):
        factors = np.array([2.0**-340, 2.0**340])
        denominators = -factors[::-1, None]
        expected = np.array([[pin.reference([(x, x, d)]) for x in factors] for d in denominators.flat])
        with np.errstate(all="raise"):
            np.testing.assert_array_equal(stable_quotient(factors, factors, denominators), expected)

    def test_broadcast_blocks_and_empty_input(self):
        v = np.full((257, 1), 2.0**900)
        w = np.full(131, 2.0**900)
        w[-1] = math.ulp(0.0)
        expected = np.broadcast_to(-w, (257, 131))
        np.testing.assert_array_equal(stable_quotient(v, w, -(2.0**900)), expected)
        assert stable_quotient(np.empty(0), 2.0, 1.0).shape == (0,)

    def test_high_rank_broadcast(self):
        x = np.ones((1,) * 32 + (2,))
        result = stable_quotient(x, x, x)
        assert not np.shares_memory(result, x)
        np.testing.assert_array_equal(result, x, strict=True)

        big = 2.0**900
        v = np.array([big, -big]).reshape((1,) * 63 + (2,))
        gaps = np.array([[big], [-big]])
        expected = np.array([[big, -big], [-big, big]]).reshape((1,) * 62 + (2, 2))
        with np.errstate(all="raise"):
            np.testing.assert_array_equal(stable_quotient(v, big, gaps), expected, strict=True)

    def test_reject_incompatible_shapes(self):
        with np.testing.assert_raises(ValueError):
            stable_quotient(np.ones(2), 1.0, np.ones(3))

    def test_reject_invalid_batch_before_computing_overflow(self):
        for name, triple in pin.cases():
            if name in ("nonfinite", "zero denominator"):
                data = np.array([(sys.float_info.max, 2.0, 1.0), triple])
                with self.subTest(inputs=triple), np.testing.assert_raises(ValueError):
                    stable_quotient(*data.T)

    def test_reject_non_binary64(self):
        for index, dtype in product(range(3), (np.int64, np.float32, np.complex128, object)):
            operands = [1.0, 1.0, 1.0]
            operands[index] = np.array([1], dtype=dtype)
            with self.subTest(index=index, dtype=dtype), np.testing.assert_raises(TypeError):
                stable_quotient(*operands)

    def test_overflow_rejects_whole_batch(self):
        with np.testing.assert_raises(OverflowError):
            stable_quotient(np.array([1.0, -sys.float_info.max]), 2.0, 1.0)

    def test_cancellation_residuals(self):
        for terms in pin.cancellations():
            with self.subTest(terms=terms):
                expected = pin.reference(terms)
                values = stable_quotient(*np.array(terms).T)
                assert math.fsum(values) == expected
                if len(terms) == 3:
                    assert expected == math.ulp(0.0)
                elif terms[0][0] == -terms[1][0]:
                    assert expected == 0.0
                else:
                    assert expected == math.ulp(1.0)

    def test_unsafe_orderings_lose_representable_values(self):
        big, small = 2.0**900, 2.0**-900
        for v, w, d in ((big, big, big), (small, small, small)):
            expected = pin.reference([(v, w, d)])
            assert v * w / d != expected
            assert stable_quotient(v, w, d) == expected
        for v, w, d in ((big, small, small), (small, big, big)):
            expected = pin.reference([(v, w, d)])
            assert v / d * w != expected
            assert stable_quotient(v, w, d) == expected
        tiny = math.ulp(0.0)
        assert (big + tiny) - big == 0.0
        assert math.fsum((big, tiny, -big)) == tiny
