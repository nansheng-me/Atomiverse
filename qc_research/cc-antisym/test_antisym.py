"""Spin-orbital exchange identities, orbital relabeling and negative controls."""

import unittest
from itertools import permutations, product

import numpy as np
from antisym import ATOL, defects
from pin import OCCUPIED, VIRTUAL, amplitudes, scalar_defects

DELTA = 2**-16


class TestDoublesExchange(unittest.TestCase):
    def test_determinant_signs(self):
        t2 = amplitudes()
        assert t2.shape == (3, 3, 4, 4)
        assert t2[2, 0, 3, 1] == 72 / 128
        assert np.count_nonzero(t2) == 3 * 2 * 4 * 3
        np.testing.assert_array_equal(t2.swapaxes(0, 1), -t2)
        np.testing.assert_array_equal(t2.swapaxes(2, 3), -t2)
        np.testing.assert_array_equal(t2.transpose(1, 0, 3, 2), t2)
        np.testing.assert_array_equal(t2.diagonal(axis1=0, axis2=1), 0)
        np.testing.assert_array_equal(t2.diagonal(axis1=2, axis2=3), 0)

    def test_all_orbital_relabelings(self):
        t2 = amplitudes()
        expected = scalar_defects(t2)
        assert all(x == 0 for x in expected.values())
        for p, q in product(permutations(OCCUPIED), permutations(VIRTUAL)):
            with self.subTest(occupied=p, virtual=q):
                reordered = t2[np.ix_(p, p, q, q)]
                np.testing.assert_allclose(reordered, amplitudes(p, q), atol=1e-12, rtol=0, equal_nan=False)
                measured = defects(reordered)
                assert measured._asdict() == expected
                measured.assert_valid()

    def check_corruption(self, t2, expected):
        reference = scalar_defects(t2)
        assert tuple(reference.values()) == expected
        for p, q in product(permutations(OCCUPIED), permutations(VIRTUAL)):
            with self.subTest(occupied=p, virtual=q):
                measured = defects(t2[np.ix_(p, p, q, q)])
                assert measured._asdict() == reference
                with np.testing.assert_raises(AssertionError):
                    measured.assert_valid()

    def test_rejects_single_sign_flip(self):
        t2 = amplitudes()
        t2[2, 0, 3, 1] *= -1
        self.check_corruption(t2, (1.125, 1.125, 1.125, 0, 0))

    def test_occupied_violation_preserves_virtual_sign(self):
        t2 = amplitudes()
        for i, j in [(0, 2), (2, 0)]:
            t2[i, j, 1, 3] += DELTA
            t2[i, j, 3, 1] -= DELTA
        self.check_corruption(t2, (2 * DELTA, 0, 2 * DELTA, 0, 0))

    def test_virtual_violation_preserves_occupied_sign(self):
        t2 = amplitudes()
        for a, b in [(1, 3), (3, 1)]:
            t2[0, 2, a, b] += DELTA
            t2[2, 0, a, b] -= DELTA
        self.check_corruption(t2, (0, 2 * DELTA, 2 * DELTA, 0, 0))

    def test_double_exchange_alone_is_insufficient(self):
        t2 = amplitudes()
        for (i, j), (a, b) in product(permutations((0, 2)), permutations((1, 3))):
            t2[i, j, a, b] += DELTA
        self.check_corruption(t2, (2 * DELTA, 2 * DELTA, 0, 0, 0))

    def test_repeated_occupied(self):
        t2 = amplitudes()
        t2[2, 2, 3, 1] = -DELTA
        self.check_corruption(t2, (2 * DELTA, DELTA, DELTA, DELTA, 0))

    def test_repeated_virtual(self):
        t2 = amplitudes()
        t2[2, 0, 3, 3] = DELTA
        self.check_corruption(t2, (DELTA, 2 * DELTA, DELTA, 0, DELTA))

    def test_strided_read_only_input(self):
        t2 = np.arange(4 * 4 * 6 * 6, dtype=float).reshape(4, 4, 6, 6)[::-2, ::2, ::2, ::-2]
        t2.setflags(write=False)
        assert t2.shape == (2, 2, 3, 3)
        assert defects(t2)._asdict() == scalar_defects(t2)

    def test_single_orbital_spaces(self):
        for shape in [(1, 1, 4, 4), (3, 3, 1, 1), (1, 1, 1, 1)]:
            assert defects(np.zeros(shape)) == (0,) * 5

    def test_inclusive_absolute_tolerance(self):
        assert ATOL == 1e-12
        t2 = np.zeros((2, 2, 2, 2))
        t2[0, 1, 0, 1] = ATOL
        defects(t2).assert_valid()
        t2[0, 1, 0, 1] = np.nextafter(ATOL, np.inf)
        measured = defects(t2)
        with np.testing.assert_raises(AssertionError):
            measured.assert_valid()

    def test_each_defect_can_fail_the_assertion(self):
        zero = defects(amplitudes())
        for field in zero._fields:
            measured = zero._replace(**{field: 2 * ATOL})
            with self.subTest(field=field), np.testing.assert_raises_regex(AssertionError, field):
                measured.assert_valid()

    def test_rejects_exchange_overflow(self):
        t2 = np.zeros((2, 2, 2, 2))
        t2[0, 1, :, :] = np.finfo(float).max
        with np.testing.assert_raises(ValueError):
            defects(t2)
        t2[1, 0, 0, 1] = np.finfo(float).max
        with np.testing.assert_raises(ValueError):
            defects(t2)

    def test_rejects_bad_shapes(self):
        wrong_rank = [(), (2, 2), (2, 2, 2), (1, 1, 1, 1, 1)]
        bad_pairs = [(0, 0, 3, 3), (2, 2, 0, 0), (3, 2, 4, 4), (2, 2, 3, 4)]
        for shape in wrong_rank + bad_pairs:
            with self.subTest(shape=shape), np.testing.assert_raises(ValueError):
                defects(np.zeros(shape))

    def test_rejects_unsupported_inputs(self):
        t2 = amplitudes()
        wrong_dtype = (t2.astype(complex), t2.astype(np.float32), t2.astype(int))
        for invalid in (t2.tolist(), np.ma.masked_array(t2), *wrong_dtype):
            with np.testing.assert_raises(TypeError):
                defects(invalid)

    def test_rejects_nonfinite_values(self):
        for invalid in (np.nan, np.inf, -np.inf):
            t2 = amplitudes()
            t2[-1, -1, -1, -1] = invalid
            with np.testing.assert_raises(ValueError):
                defects(t2)
