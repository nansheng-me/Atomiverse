"""Regression of the many-spin XX quench against free fermions."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from pin import TIMES, reference
from quench import XXChain


class TestXXChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chain = XXChain()
        cls.oracle = reference(TIMES)
        cls.fine = cls.chain.trajectory(TIMES, m=32)
        cls.coarse = cls.chain.trajectory(TIMES, m=26)

    def test_dimer(self):
        # The up-down state evolves to cos(t/2)|10> - i sin(t/2)|01>.
        for result in (reference(TIMES, 2), XXChain(2).trajectory(TIMES)):
            assert_allclose(result["occupation"][:, 0], np.cos(np.array(TIMES) / 2) ** 2, atol=1e-12, rtol=0)
            assert_allclose(result["current"][:, 0], np.sin(TIMES) / 2, atol=1e-12, rtol=0)

    def test_longdouble_time(self):
        for length, chain in ((2, XXChain(2)), (12, self.chain)):
            with self.subTest(length=length):
                current = chain.trajectory([np.longdouble(0.25)])["current"]
                assert_array_equal(current, chain.trajectory([0.25])["current"])
                assert_allclose(current, reference([0.25], length)["current"], atol=1e-10, rtol=0)

    def test_half_filling_requires_even_length(self):
        with np.testing.assert_raises(ValueError):
            XXChain(3)
        with np.testing.assert_raises(ValueError):
            reference(TIMES, 3)

    def test_initial_state_and_shapes(self):
        assert_array_equal(TIMES, [0, 0.125, 0.5, 1, 1.5])
        shapes = {"occupation": (5, 12), "imbalance": (5,), "current": (5, 11)}
        for result in (self.fine, self.coarse):
            for name in (*shapes, "norm_squared", "energy", "energy_squared"):
                assert_array_equal(result[name].shape, shapes.get(name, (5,)))
                np.testing.assert_equal(np.isfinite(result[name]).all(), True)
            assert_array_equal(result["occupation"][0], [1, 0] * 6)
            assert_array_equal(result["imbalance"][0], 1)
            assert_array_equal(result["current"][0], 0)

    def test_oracle_pins(self):
        # pin.py stdout, NumPy 2.6.0 / SciPy 1.18.1, open L=12, J=1, even sites up.
        # n_0(0.5), imbalance(1.5), j_0(0.125), j_5(1.0).
        assert_allclose(
            [
                self.oracle["occupation"][2, 0],
                self.oracle["imbalance"][4],
                self.oracle["current"][1, 0],
                self.oracle["current"][3, 5],
            ],
            [0.940050585744933, -0.1992235764270572, 0.06217511428770139, -0.2883624037289425],
            atol=1e-12,
            rtol=0,
        )

    def test_trajectory_and_refinement(self):
        for name in ("occupation", "imbalance", "current"):
            expected = self.oracle[name]
            with self.subTest(observable=name):
                assert_allclose(self.fine[name], expected, atol=1e-10, rtol=0)
                assert_allclose(self.coarse[name], expected, atol=1e-10, rtol=0)
                assert_allclose(self.fine[name], self.coarse[name], atol=1e-10, rtol=0)

    def test_conservation(self):
        for result in (self.fine, self.coarse):
            assert_allclose(result["norm_squared"], 1, atol=1e-11, rtol=0)
            assert_allclose(result["occupation"].sum(axis=1), 6, atol=1e-11, rtol=0)
            assert_allclose(result["energy"], 0, atol=1e-11, rtol=0)
            # Eleven distinct bond flips of amplitude 1/2 are orthogonal.
            assert_allclose(result["energy_squared"], 11 / 4, atol=1e-11, rtol=0)

    def test_reversed_time_fails_current_check(self):
        reverse = self.chain.trajectory([-0.125])
        expected = self.oracle["current"][1]
        assert_allclose(reverse["occupation"][0], self.oracle["occupation"][1], atol=1e-10, rtol=0)
        assert_allclose(reverse["current"][0], -expected, atol=1e-10, rtol=0)
        np.testing.assert_array_less(1e-3, abs(reverse["current"][0, 0] - expected[0]))
        with np.testing.assert_raises(AssertionError):
            assert_allclose(reverse["current"][0], expected, atol=1e-10, rtol=0)
