"""Unit checks and a momentum-conservation regression on full meshes."""

import unittest
from fractions import Fraction
from math import prod

import numpy as np
from kmesh import map_k_plus_q
from numpy.testing import assert_array_equal, assert_array_less, assert_raises_regex
from pin import CASES, GAMMA, exact_map


def check_translation(actual, expected):
    destinations, wraps = actual
    assert_array_equal(destinations, expected[0], err_msg="wrong destination")
    assert_array_equal(wraps, expected[1], err_msg="wrong reciprocal wrap")


def lost_wrap_control():
    """Keep the correct permutation but erase G_y at source (0, 2, 0)."""
    mesh, steps = (2, 3, 1), (0, 1, 0)
    destinations, wraps = map_k_plus_q(mesh, steps)
    wraps[2, 1] = 0
    check_translation((destinations, wraps), exact_map(mesh, GAMMA, steps))


class TestKMesh(unittest.TestCase):
    def test_exact_destinations_and_wraps(self):
        for mesh, origin, steps in CASES:
            with self.subTest(mesh=mesh, origin=origin, steps=steps):
                result = map_k_plus_q(mesh, steps)
                check_translation(result, exact_map(mesh, origin, steps))
                for array in result:
                    assert_array_equal(array.dtype.kind, "i")
                    assert_array_equal(array.flags.c_contiguous, True)

    def test_lost_wrap_fails(self):
        with assert_raises_regex(AssertionError, "wrong reciprocal wrap"):
            lost_wrap_control()

    def test_plus_direction_on_odd_axis(self):
        destination, _ = map_k_plus_q((1, 3, 1), (0, 1, 0))
        assert_array_equal(destination, [1, 2, 0])

    def test_zero_transfer(self):
        mesh = np.array([3, 2, 4], dtype=np.uint32)
        destinations, wraps = map_k_plus_q(mesh, np.zeros(3, dtype=np.int32))
        assert_array_equal(destinations, np.arange(prod(mesh)))
        assert_array_equal(wraps, np.zeros((prod(mesh), 3), dtype=np.int64))

    def test_permutation_and_inverse(self):
        for mesh, _, steps in CASES:
            with self.subTest(mesh=mesh, steps=steps):
                destinations, wraps = map_k_plus_q(mesh, steps)
                inverse, reverse_wraps = map_k_plus_q(mesh, tuple(-t for t in steps))
                identity = np.arange(prod(mesh))
                assert_array_equal(np.sort(destinations), identity)
                assert_array_equal(inverse[destinations], identity)
                assert_array_equal(reverse_wraps[destinations], -wraps)

    def test_momentum_conservation(self):
        for mesh, origin, steps in CASES:
            with self.subTest(mesh=mesh, origin=origin, steps=steps):
                points = np.array(list(np.ndindex(mesh))) / np.array(mesh)
                points += [float(Fraction(x)) for x in origin]
                destinations, wraps = map_k_plus_q(mesh, steps)
                residual = points + np.divide(steps, mesh) - points[destinations] - wraps
                assert_array_less(np.linalg.norm(residual, axis=1), 1e-12)

    def test_invalid_triplets(self):
        valid = (1, 1, 1)
        for bad in (1, np.array(1), b"123", (), (1, 2), (1, 1, 1, 1), [[1, 1, 1]], np.ones((3, 1), dtype=int)):
            with self.subTest(bad=bad):
                with assert_raises_regex(ValueError, "mesh must have shape"):
                    map_k_plus_q(bad, valid)
                with assert_raises_regex(ValueError, "q_steps must have shape"):
                    map_k_plus_q(valid, bad)
        for bad in (True, np.bool_(False), 1.0, 0.5, "1", None, np.timedelta64(1, "ns")):
            with self.subTest(bad=bad):
                with assert_raises_regex(TypeError, "mesh must contain"):
                    map_k_plus_q((1, bad, 1), valid)
                with assert_raises_regex(TypeError, "q_steps must contain"):
                    map_k_plus_q(valid, (1, bad, 1))

    def test_invalid_sizes(self):
        for size in (0, -1):
            with self.subTest(size=size), assert_raises_regex(ValueError, "positive"):
                map_k_plus_q((size, 2, 3), (0, 0, 0))
        with assert_raises_regex(OverflowError, "addressable size"):
            map_k_plus_q((2**32, 2**32, 1), (0, 0, 0))

    def test_integer_limits(self):
        low, high = -(2**63), 2**63 - 1
        mesh = (2, 1, 1)
        steps = (high - 1, low, high)
        check_translation(map_k_plus_q(mesh, steps), exact_map(mesh, GAMMA, steps))
        for step in (low - 1, high, np.uint64(high + 1)):
            with self.subTest(step=step), assert_raises_regex(OverflowError, "translated mesh labels"):
                map_k_plus_q(mesh, (step, 0, 0))
