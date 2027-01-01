"""Check the logical tensor and the physical MP2 tile independently."""

import unittest

import numpy as np
from layout import ovov
from pin import cases, reference


class TestOvov(unittest.TestCase):
    def test_elements_and_offsets(self):
        for name, _, eri, blocks, atol in cases():
            expected = reference(name, eri, blocks, atol)
            u, v, w, _ = expected.shape
            i, a, j, b = np.indices(expected.shape, sparse=True)
            offsets = i + u * (a + v * (j + w * b))
            for order in ("C", "F", "sliced"):
                with self.subTest(case=name, order=order):
                    inputs = (eri, *blocks)
                    if order == "sliced":
                        inputs = tuple(np.repeat(x, 2, axis=0)[::2] for x in inputs)
                    else:
                        inputs = tuple(np.asarray(x, order=order) for x in inputs)
                    actual = ovov(*inputs)
                    assert actual.shape == expected.shape
                    assert actual.dtype == np.float64
                    assert actual.flags.f_contiguous
                    assert np.isfinite(actual).all()
                    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, equal_nan=False)
                    raw = actual.ravel(order="K")
                    np.testing.assert_allclose(raw[offsets], expected, atol=atol, rtol=0, equal_nan=False)

    def test_reject_row_major_read_of_same_buffer(self):
        name, _, eri, blocks, atol = next(cases())
        expected = reference(name, eri, blocks, atol)
        actual = ovov(eri, *blocks)
        wrong = actual.ravel(order="K").reshape(actual.shape, order="C")
        assert np.shares_memory(actual, wrong)
        error = np.max(np.abs(wrong - expected))
        assert np.isfinite(error) and error > 1e-8
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, equal_nan=False)
        with np.testing.assert_raises(AssertionError):
            np.testing.assert_allclose(wrong, expected, atol=atol, rtol=0, equal_nan=False)

    def test_invalid_dimensions(self):
        eri = np.ones((2,) * 4)
        c = np.eye(2)
        for shape in ((2, 2, 2), (2, 2, 2, 3), (0,) * 4):
            with self.subTest(eri=shape), np.testing.assert_raises_regex(ValueError, "AO tensor"):
                ovov(np.empty(shape), c, c, c, c)
        for shape in ((2,), (3, 2), (2, 0)):
            with self.subTest(block=shape), np.testing.assert_raises_regex(ValueError, "coefficient"):
                ovov(eri, c, c, c, np.empty(shape))

    def test_invalid_values(self):
        for value in (1j, np.inf, np.nan):
            for index in range(5):
                with self.subTest(value=value, index=index):
                    c = np.eye(2)
                    inputs = [np.ones((2,) * 4), c, c, c, c]
                    inputs[index] = np.full(inputs[index].shape, value)
                    with np.testing.assert_raises(ValueError):
                        ovov(*inputs)
