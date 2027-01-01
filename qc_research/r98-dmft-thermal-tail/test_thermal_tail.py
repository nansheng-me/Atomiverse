"""Independent thermal trace and local-moment sum rule for the Hubbard atom."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_less, assert_equal, assert_raises
from pin import atomic_trace
from thermal_tail import spin_response


class SpinResponseTest(unittest.TestCase):
    def test_rejects_unphysical_inputs(self):
        for u, beta, n_tau in (
            (-1, [1], 17),
            (np.inf, [1], 17),
            (2, [], 17),
            (2, [[1]], 17),
            (2, [1, 0], 17),
            (2, [np.nan], 17),
            (2, [1], 0),
        ):
            with self.subTest(u=u, beta=beta, n_tau=n_tau):
                assert_raises(ValueError, spin_response, u, beta, n_tau)

    def test_free_atom_even_grid(self):
        # All four states have equal weight. Two have squared spin 1/4.
        chi, total, moment2 = spin_response(0, [2], 8)
        assert_equal(chi.dtype, np.complex128)
        assert_allclose(chi, [[0.25] + [0.0] * 7], rtol=0, atol=1e-12)
        assert_allclose(total, [0.125], rtol=0, atol=1e-13)
        assert_allclose(moment2, [0.5], rtol=0, atol=1e-13)

    def test_subnormal_beta(self):
        args = (0.0, [1e-310], 1)
        trace = next(atomic_trace(*args))
        chi, total, moment2 = spin_response(*args)
        assert_equal(np.isfinite(total), True)
        assert_equal(total, [trace["variance"]])
        assert_equal(chi, [trace["chi_zz"]])
        assert_equal(moment2, [trace["moment2"]])

    def test_thermal_sum_rule(self):
        pin = Path(__file__).with_name("pin.py")
        rows = json.loads(subprocess.check_output([sys.executable, "-B", pin]))
        beta = np.array([0.125, 0.5, 1.0, 4.0, 16.0, 64.0])
        for u in (0.0, 2.0):
            with self.subTest(u=u):
                cases = [row for row in rows if row["u"] == u]
                assert_equal([row["beta"] for row in cases], beta.tolist())
                variance = np.array([row["variance"] for row in cases])
                expected = [row["chi_zz"] for row in cases]
                occupation = [row["moment2"] for row in cases]

                chi, total, moment2 = spin_response(u, beta, 17)
                assert_equal(chi.shape, (beta.size, 17))
                for value in (chi, total, moment2):
                    assert_equal(np.isfinite(value), True)
                assert_allclose(chi, expected, rtol=0, atol=1e-12)
                assert_allclose(moment2, occupation, rtol=0, atol=1e-13)
                assert_allclose(chi[:, 0] / beta, variance, rtol=0, atol=1e-13)
                assert_allclose(total, variance, rtol=0, atol=1e-13)
                assert_allclose(total, moment2 / 4, rtol=0, atol=1e-13)

                without_static = chi[:, 1:].sum(axis=-1) / beta
                assert_array_less(0.1, abs(without_static - variance))
