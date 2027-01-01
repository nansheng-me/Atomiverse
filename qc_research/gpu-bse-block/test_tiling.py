"""Check the CPU tile plan and complete spin actions against independent dense pins."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import tiling
from fixtures.bse.bse import solve
from pin import SCALAR_HA, cases


def check_action(actual, expected, atol):
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, equal_nan=False, err_msg="BSE action mismatch")


class TestPlan(TestCase):
    def test_budget_boundaries(self):
        for width in (1, 4, 37):
            for edge in (1, 5, 8, 32):
                limit = 8 * (64 * width + edge**2 + edge * width)
                assert tiling.tile_size(32, width, limit) == edge
                if edge > 1:
                    assert tiling.tile_size(32, width, limit - 1) == edge - 1
                else:
                    with np.testing.assert_raises_regex(ValueError, "budget"):
                        tiling.tile_size(32, width, limit - 1)
            assert tiling.tile_size(32, width, 10**40) == 32

    def test_positive_integers(self):
        for value in (0, -1, 1.5, True, np.bool_(True), "5"):
            for args in ((value, 1, 128), (1, value, 128), (1, 1, value)):
                with np.testing.assert_raises_regex(ValueError, "positive integer"):
                    tiling.tile_size(*args)

    def test_coverage(self):
        for edge in (1, 5, 8, 32):
            hits = np.zeros((32, 32), dtype=int)
            for rows, cols in tiling.tiles(32, edge):
                for panel in (rows, cols):
                    assert 0 <= panel.start < panel.stop <= 32
                    assert panel.stop - panel.start <= edge
                hits[rows, cols] += 1
            np.testing.assert_array_equal(hits, 1)


class TestAction(TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.eps, cls.eri, cls.m, cls.x, cls.atol = list(cases())[1]
        cls.dense = solve(cls.eps, cls.eri, cls.m)
        cls.inputs = (cls.eps, cls.eri, cls.dense["w"], cls.m)

    def test_analytic_pair(self):
        _, eps, eri, m, x, atol = next(cases())
        dense = solve(eps, eri, m)
        for spin in ("triplet", "singlet"):
            expected = np.array([[SCALAR_HA[spin]]])
            check_action(dense["h_" + spin] @ x, expected, atol)
            check_action(tiling.apply(eps, eri, dense["w"], m, x, spin, 32), expected, atol)

    def test_silicon(self):
        for spin in ("triplet", "singlet"):
            for x in (self.x[:, :1], self.x):
                expected = self.dense["h_" + spin] @ x
                for edge in (1, 5, 8, 13, 17, 32):
                    with self.subTest(spin=spin, width=x.shape[1], edge=edge):
                        budget = 8 * (2 * x.size + edge**2 + edge * x.shape[1])
                        check_action(tiling.apply(*self.inputs, x, spin, budget), expected, self.atol)

    def test_buffer_bytes(self):
        allocate = np.empty
        buffers = []

        def track(shape):
            array = allocate(shape)
            buffers.append(array)
            return array

        with patch.object(np, "empty", track):
            with np.testing.assert_raises_regex(ValueError, "budget"):
                tiling.apply(*self.inputs, self.x, "singlet", 2087)
            assert not buffers
            for budget, edge in ((2088, 1), (2407, 4), (2408, 5), (11264, 32)):
                buffers.clear()
                result = tiling.apply(*self.inputs, self.x, "singlet", budget)
                assert [a.shape for a in buffers] == [(32, 4), (32, 4), (edge, edge), (edge, 4)]
                assert all(a.flags.owndata and a.dtype == np.float64 for a in buffers)
                assert result is buffers[1]
                actual = sum(a.nbytes for a in buffers)
                assert actual == 8 * (256 + edge**2 + 4 * edge)
                assert actual <= budget

    def test_missing_tail_detected(self):
        x = self.x[:, -1:]
        expected = self.dense["h_singlet"] @ x
        assert np.max(np.abs(expected)) > self.atol
        budget = 8 * (64 + 25 + 5)
        check_action(tiling.apply(*self.inputs, x, "singlet", budget), expected, self.atol)
        incomplete = [(r, c) for r, c in tiling.tiles(32, 5) if c.stop - c.start == 5]
        with patch.object(tiling, "tiles", return_value=incomplete):
            broken = tiling.apply(*self.inputs, x, "singlet", budget)
        np.testing.assert_array_equal(broken, np.zeros_like(x))
        with np.testing.assert_raises_regex(AssertionError, "BSE action mismatch"):
            check_action(broken, expected, self.atol)

    def test_masked_inputs(self):
        args = [*self.inputs, self.x, "singlet", 2408]
        for pos in (0, 1, 2, 4):
            with self.subTest(position=pos):
                bad = args[pos].copy()
                bad.flat[-1] = np.nan
                bad = np.ma.masked_invalid(bad)
                with np.testing.assert_raises_regex(ValueError, "masked"):
                    tiling.apply(*args[:pos], bad, *args[pos + 1 :])

    def test_invalid_inputs(self):
        args = [*self.inputs, self.x, "triplet", 2408]
        for pos, value in (
            (0, self.eps[:, None]),
            (0, -self.eps),
            (1, self.eri[:-1]),
            (2, self.eri.astype(complex)),
            (3, 0),
            (3, self.eps.size),
            (3, 4.0),
            (4, self.x[:, 0]),
            (4, self.x[:-1]),
            (4, self.x[:, :0]),
            (4, self.x.astype(np.float32)),
            (5, "doublet"),
        ):
            with np.testing.assert_raises(ValueError):
                tiling.apply(*args[:pos], value, *args[pos + 1 :])
        for pos in (0, 1, 2, 4):
            bad = args[pos].copy()
            bad.flat[-1] = np.nan if pos % 2 else np.inf
            with np.testing.assert_raises_regex(ValueError, "finite"):
                tiling.apply(*args[:pos], bad, *args[pos + 1 :])
