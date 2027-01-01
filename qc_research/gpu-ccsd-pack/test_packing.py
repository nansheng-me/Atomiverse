"""Compare each direction against dense labels, independently of any round trip."""

import unittest
from math import comb

import numpy as np
from packing import Layout
from pin import CASES, reference


def assert_exact(actual, expected):
    np.testing.assert_equal(actual.shape, expected.shape)
    np.testing.assert_equal(actual.dtype, np.dtype("float64"))
    np.testing.assert_equal(np.isfinite(actual).all(), True)
    np.testing.assert_allclose(actual, expected, atol=0, rtol=0, equal_nan=False)


class TestPacking(unittest.TestCase):
    def test_decode_covers_each_sector_in_order(self):
        for dims in CASES:
            with self.subTest(dims=dims):
                layout = Layout(*dims)
                sectors, vector, _, _ = reference(*dims)
                np.testing.assert_equal(layout.sizes, tuple(map(len, sectors)))
                decoded = [layout.decode(k) for k in range(vector.size)]
                np.testing.assert_equal(len(set(decoded)), vector.size)
                np.testing.assert_equal(decoded, [key for sector in sectors for key in sector])

    def test_decode_sector_boundaries(self):
        layout = Layout(5, 3, 2)
        np.testing.assert_equal(layout.sizes, (6, 3, 6, 3, 36))
        endpoints = {
            0: (0, 0),
            5: (2, 1),
            6: (1, 0, 1, 0),
            8: (2, 1, 1, 0),
            9: (3, 2),
            14: (4, 4),
            15: (4, 3, 3, 2),
            17: (4, 3, 4, 3),
            18: (0, 3, 0, 2),
            53: (2, 4, 1, 4),
        }
        for k, key in endpoints.items():
            np.testing.assert_equal(layout.decode(k), key)

    def test_decode_large_pair_row_without_allocating_tensors(self):
        row = 2**28
        layout = Layout(row + 3, row + 1, 0)
        start = layout.sizes[0] + comb(row, 2)
        np.testing.assert_equal(layout.decode(start - 1), (row - 1, row - 2, 1, 0))
        np.testing.assert_equal(layout.decode(start), (row, 0, 1, 0))

    def test_pack_dense_labels(self):
        for dims in CASES:
            with self.subTest(dims=dims):
                _, vector, t1, t2 = reference(*dims)
                assert_exact(Layout(*dims).pack(t1, t2), vector)

    def test_unpack_full_signed_tensors(self):
        for dims in CASES:
            with self.subTest(dims=dims):
                _, vector, t1, t2 = reference(*dims)
                singles, doubles = Layout(*dims).unpack(vector)
                assert_exact(singles, t1)
                assert_exact(doubles, t2)

    def test_unpack_exchange_and_forbidden_entries(self):
        layout = Layout(7, 4, 2)
        vector = np.arange(1, sum(layout.sizes) + 1) * -0.125
        singles, doubles = layout.unpack(vector)
        assert_exact(doubles.swapaxes(0, 1), -doubles)
        assert_exact(doubles.swapaxes(2, 3), -doubles)
        np.testing.assert_equal(doubles.diagonal(axis1=0, axis2=1), 0)
        np.testing.assert_equal(doubles.diagonal(axis1=2, axis2=3), 0)
        occ = np.array([0, 0, 0, 0, 1, 1])
        vir = np.array([0, 0, 0, 1, 1, 1, 1, 1])
        forbidden = np.add.outer(occ, occ)[:, :, None, None] != np.add.outer(vir, vir)
        np.testing.assert_equal(doubles[forbidden], 0)
        np.testing.assert_equal(singles[occ[:, None] != vir], 0)
        assert_exact(layout.pack(singles, doubles), vector)

    def test_swapped_mixed_slots_fail_dense_comparison(self):
        _, vector, _, expected = reference(5, 3, 2)
        wrong = vector.copy()
        wrong[[18, 19]] = wrong[[19, 18]]
        _, actual = Layout(5, 3, 2).unpack(wrong)
        np.testing.assert_equal(actual[0, 3, 0, 2], expected[0, 3, 0, 3])
        np.testing.assert_equal(np.count_nonzero(actual != expected), 8)
        with np.testing.assert_raises(AssertionError):
            assert_exact(actual, expected)

    def test_empty_vector(self):
        for dims in ((1, 0, 0), (3, 3, 3), (2, 0, 2)):
            with self.subTest(dims=dims):
                layout = Layout(*dims)
                _, vector, t1, t2 = reference(*dims)
                assert_exact(layout.pack(t1, t2), vector)
                actual1, actual2 = layout.unpack(vector)
                assert_exact(actual1, t1)
                assert_exact(actual2, t2)
                with np.testing.assert_raises(IndexError):
                    layout.decode(0)

    def test_invalid_counts_and_ranks(self):
        for dims in ((0, 0, 0), (3, -1, 0), (3, 4, 0), (3, 2, -1), (3, 0, 4)):
            with self.subTest(dims=dims), np.testing.assert_raises(ValueError):
                Layout(*dims)
        layout = Layout(5, 3, 2)
        for value in (1.5, True, np.bool_(False)):
            with np.testing.assert_raises(TypeError):
                Layout(5, value, 1)
            with np.testing.assert_raises(TypeError):
                layout.decode(value)
        for value in (-1, 54):
            with np.testing.assert_raises(IndexError):
                layout.decode(value)

    def test_invalid_amplitudes(self):
        layout = Layout(5, 3, 2)
        _, vector, t1, t2 = reference(5, 3, 2)
        for invalid in (vector[:-1], np.zeros(55), vector[:, None]):
            with np.testing.assert_raises(ValueError):
                layout.unpack(invalid)
        with np.testing.assert_raises(TypeError):
            layout.unpack(vector.astype(complex))
        with np.testing.assert_raises(ValueError):
            layout.pack(t1.ravel(), t2)
        with np.testing.assert_raises(ValueError):
            layout.pack(t1, t2[0])
