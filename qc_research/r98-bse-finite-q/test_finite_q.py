"""Check finite-q pairing against independent, exact reciprocal-space searches."""

import unittest
from fractions import Fraction

import numpy as np
from finite_q import FiniteQMesh
from pin import MESH, Q, centered_points, exact_pairs


def check_pairs(result, rows):
    electrons, images = result
    np.testing.assert_array_equal(electrons, [e for _, e, _ in rows], strict=True)
    np.testing.assert_array_equal(images, [g for _, _, g in rows], strict=True)


class TestFiniteQMesh(unittest.TestCase):
    def test_centered_mesh_regression(self):
        electrons, images = FiniteQMesh(MESH).pairs((1 / 3, -1 / 4, 1 / 2))
        check_pairs((electrons, images), exact_pairs(MESH, Q))
        np.testing.assert_equal(len(electrons), 24)
        np.testing.assert_equal(np.count_nonzero(images.any(axis=1)), 18)
        np.testing.assert_equal(electrons[17], 6)
        np.testing.assert_array_equal(images[17], (1, -1, 1))

    def test_bijection_conservation_and_inverse(self):
        for mesh, q in [
            (MESH, Q),
            ((2, 3, 4), (0, 0, 0)),
            ((1, 5, 1), (-2, Fraction(2, 5), 1)),
            ((4, 1, 3), (Fraction(-5, 4), 0, Fraction(-2, 3))),
        ]:
            with self.subTest(mesh=mesh, q=q):
                grid = FiniteQMesh(mesh)
                points = np.array(centered_points(mesh), dtype=float)
                transfer = np.array(q, dtype=float)
                electrons, images = grid.pairs(transfer)
                check_pairs((electrons, images), exact_pairs(mesh, q))
                indices = np.arange(len(points))
                np.testing.assert_array_equal(np.sort(electrons), indices)
                np.testing.assert_allclose(points + transfer, points[electrons] + images, atol=1e-12, rtol=0)
                holes, reverse = grid.pairs(-transfer)
                check_pairs((holes, reverse), exact_pairs(mesh, tuple(-x for x in q)))
                np.testing.assert_array_equal(holes[electrons], indices)
                np.testing.assert_array_equal(reverse[electrons], -images)

    def test_unreduced_transfer(self):
        grid = FiniteQMesh(MESH)
        electrons, images = grid.pairs(Q)
        for offset in [(2, -1, 3), (10**16, 0, 0)]:
            q = tuple(x + delta for x, delta in zip(Q, offset, strict=True))
            shifted, wraps = grid.pairs(q)
            check_pairs((shifted, wraps), exact_pairs(MESH, q))
            np.testing.assert_array_equal(shifted, electrons)
            np.testing.assert_array_equal(wraps, images + offset)

    def test_exact_floating_lattice_vector(self):
        mesh = (3, 1, 1)
        grid = FiniteQMesh(mesh)
        for x in (2**52 + 1, -(2**52 + 1)):
            with self.subTest(x=x):
                check_pairs(grid.pairs((float(x), 0, 0)), exact_pairs(mesh, (x, 0, 0)))

    def test_off_grid(self):
        for mesh, q in [(MESH, (Fraction(1, 6), *Q[1:])), ((2, 4, 2), Q)]:
            with self.subTest(mesh=mesh, q=q):
                grid = FiniteQMesh(mesh)
                with np.testing.assert_raises_regex(ValueError, "commensurate"):
                    grid.pairs(q)
                with np.testing.assert_raises_regex(ValueError, "0 matches"):
                    exact_pairs(mesh, q)

    def test_absolute_step_tolerance(self):
        grid = FiniteQMesh(MESH)
        check_pairs(grid.pairs((0, 0, 5e-13)), exact_pairs(MESH, (0, 0, 0)))
        with np.testing.assert_raises_regex(ValueError, "commensurate"):
            grid.pairs((0, 0, 0.5 + 6e-13))

    def test_exact_step_boundary(self):
        mesh = (2, 1, 1)
        grid = FiniteQMesh(mesh)
        identity = exact_pairs(mesh, (0, 0, 0))
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                check_pairs(grid.pairs((Fraction(sign, 2 * 10**12), 0, 0)), identity)
                with np.testing.assert_raises_regex(ValueError, "commensurate"):
                    grid.pairs((Fraction(sign, 2 * 10**12 - 1), 0, 0))

    def test_numpy_integer_fractions(self):
        mesh = (2, 1, 1)
        grid = FiniteQMesh(mesh)
        identity = exact_pairs(mesh, (0, 0, 0))
        for integer in (int, np.int64):
            with self.subTest(integer=integer, case="near zero"):
                q = Fraction(integer(1), integer(10**13))
                check_pairs(grid.pairs((q, 0, 0)), identity)
            with self.subTest(integer=integer, case="overflow"):
                q = Fraction(integer(2**62), integer(1))
                with np.testing.assert_raises_regex(ValueError, "signed 64-bit"):
                    grid.pairs((q, 0, 0))

    def test_exact_pairs_numpy_integer_inputs(self):
        # For q = m - 1/n the electron is one point back. Only hole zero crosses the lower boundary.
        for n, m, dtype in [(3, 1, np.uint8), (32, 2, np.int8), (2, 2**62 - 1, np.int64)]:
            expected = [(0, n - 1, (m - 1, 0, 0))]
            expected.extend((h, h - 1, (m, 0, 0)) for h in range(1, n))
            for integer in (int, dtype):
                q = Fraction(integer(m * n - 1), integer(n))
                for mesh in ((n, 1, 1), np.array([n, 1, 1], dtype=dtype)):
                    with self.subTest(mesh=mesh, integer=integer):
                        np.testing.assert_equal(exact_pairs(mesh, (q, 0, 0)), expected)

    def test_rounded_shift_limits(self):
        mesh = (2, 1, 1)
        grid = FiniteQMesh(mesh)
        for shift, direction in [(-(2**63), -1), (2**63 - 2, 1)]:
            with self.subTest(shift=shift):
                q = (shift + Fraction(direction, 10**12)) / 2
                check_pairs(grid.pairs((q, 0, 0)), exact_pairs(mesh, (Fraction(shift, 2), 0, 0)))
                with np.testing.assert_raises_regex(ValueError, "signed 64-bit"):
                    grid.pairs((Fraction(shift + direction, 2), 0, 0))

    def test_invalid_mesh(self):
        for mesh in [(3, 4), (3, 0, 2), (-1, 4, 2), (3.0, 4, 2), (3, True, 2)]:
            with self.subTest(mesh=mesh), np.testing.assert_raises_regex(ValueError, "positive integers"):
                FiniteQMesh(mesh)

    def test_invalid_transfer(self):
        grid = FiniteQMesh(MESH)
        for q in [(0, 0), (0, 1j, 0), (0, "1", 0), (True, 0, 0), (np.nan, 0, 0), (0, np.inf, 0), (0, 0, 2**62)]:
            with self.subTest(q=q), np.testing.assert_raises(ValueError):
                grid.pairs(q)

    def test_missing_and_time_components(self):
        grid = FiniteQMesh(MESH)
        for values in (
            np.ma.array([2, 1, 1], mask=[True, False, False]),
            (1, np.ma.masked, 1),
            np.array([2, 1, 1], dtype="datetime64[ns]"),
            np.array([2, 1, 1], dtype="timedelta64[ns]"),
            (1, np.timedelta64(2, "ns"), 1),
        ):
            with self.subTest(values=values, argument="mesh"):
                np.testing.assert_raises(ValueError, FiniteQMesh, values)
                np.testing.assert_raises(ValueError, exact_pairs, values, (0, 0, 0))
            with self.subTest(values=values, argument="q"):
                np.testing.assert_raises(ValueError, grid.pairs, values)
                np.testing.assert_raises(ValueError, exact_pairs, MESH, values)

        for x in (0.0, 0.5):
            with self.subTest(hidden=x):
                np.testing.assert_raises(ValueError, grid.pairs, np.ma.array([0, x, 0], mask=[False, True, False]))
        check_pairs(FiniteQMesh(np.ma.array(MESH)).pairs(np.ma.array(Q)), exact_pairs(MESH, Q))

    def test_exact_pairs_requires_three_axes(self):
        for mesh in ((), (1, 1), (1, 1, 1, 1), (True, 1, 1), (1.0, 1, 1), (0, 1, 1), (-1, 1, 1)):
            with self.subTest(mesh=mesh):
                np.testing.assert_raises(ValueError, exact_pairs, mesh, (0,) * len(mesh))
        for q in ((), (0, 0), (0, 0, 0, 0), (False, 0, 0), (0.0, 0, 0)):
            with self.subTest(q=q):
                np.testing.assert_raises(ValueError, exact_pairs, MESH, q)

    def test_comparison_detects_wrong_sign_and_missing_images(self):
        rows = exact_pairs(MESH, Q)
        grid = FiniteQMesh(MESH)
        backward = grid.pairs(tuple(-x for x in Q))
        np.testing.assert_equal(backward[0][17], 10)
        with np.testing.assert_raises(AssertionError):
            check_pairs(backward, rows)
        electrons, images = grid.pairs(Q)
        with np.testing.assert_raises(AssertionError):
            check_pairs((electrons, np.zeros_like(images)), rows)
