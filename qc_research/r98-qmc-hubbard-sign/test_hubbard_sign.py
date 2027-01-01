"""Check determinant weights against exact Fock traces and analytic spectra."""

import unittest
from fractions import Fraction

import numpy as np
from hubbard_sign import field_weights
from pin import exact_traces

ATOL = 1e-10
SQUARE = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]])
TRIANGLE = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])


class HubbardSignTest(unittest.TestCase):
    def check_cycle(self, graph, count, negative):
        fields, traces = exact_traces(len(graph))
        np.testing.assert_equal(len(fields), count)
        np.testing.assert_equal(len(np.unique(fields, axis=0)), count)
        weights = traces.prod(axis=1)
        np.testing.assert_equal(sum(weights < 0), negative)
        np.testing.assert_equal(sum(weights == 0), 0)

        result = field_weights(graph, fields)
        reference = traces.astype(float)
        np.testing.assert_array_equal(result.spin_sign, np.sign(reference))
        assert np.isfinite(result.spin_logabs).all()
        np.testing.assert_allclose(result.spin_logabs, np.log(abs(reference)), atol=ATOL, rtol=0)
        expected = weights.astype(float)
        np.testing.assert_array_equal(result.sign, np.sign(expected))
        np.testing.assert_allclose(result.logabs, np.log(abs(expected)), atol=ATOL, rtol=0)
        return fields, traces, weights, result

    def test_square_pairing(self):
        sublattice = np.diag([1, -1, 1, -1])
        np.testing.assert_array_equal(sublattice @ SQUARE @ sublattice, -SQUARE)
        fields, traces, weights, result = self.check_cycle(SQUARE, 4096, 0)
        np.testing.assert_equal(min(weights), Fraction(139858796529, 262144))
        total = fields.sum(axis=(1, 2))
        for (plus, minus), power in zip(traces, total, strict=True):
            np.testing.assert_equal(plus, Fraction(8) ** int(power) * minus)
        np.testing.assert_array_equal(result.spin_sign[:, 0], result.spin_sign[:, 1])
        np.testing.assert_allclose(
            result.spin_logabs[:, 0] - result.spin_logabs[:, 1],
            np.log(8) * total,
            atol=ATOL,
            rtol=0,
        )
        assert result.sign.min() >= 0

    def test_uniform_complete_bipartite(self):
        for m in (15, 50):
            with self.subTest(m=m):
                graph = np.kron([[0, 1], [1, 0]], np.ones((m, m)))
                result = field_weights(graph, np.ones((1, 3, 2 * m)))
                # K(m,m) has levels +m, -m and 2m-2 zeros. Uniform D commutes with T.
                levels = np.array([m, -m] + [0] * (2 * m - 2))
                powers = 3 * levels[:, None] + [9, -9]
                logs = np.logaddexp(0, np.log(2) * powers).sum(axis=0)
                np.testing.assert_array_equal(result.spin_sign[0], [1, 1])
                np.testing.assert_equal(result.sign[0], 1)
                np.testing.assert_allclose(result.spin_logabs[0], logs, atol=ATOL, rtol=0)
                np.testing.assert_allclose(result.logabs[0], logs.sum(), atol=ATOL, rtol=0)

    def test_triangle_negative_witness(self):
        fields, traces, weights, result = self.check_cycle(TRIANGLE, 512, 12)
        witness = [[1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
        index = fields.tolist().index(witness)
        np.testing.assert_equal(traces[index, 0], Fraction(15597088011, 16777216))
        np.testing.assert_equal(traces[index, 1], Fraction(-123388299, 4096))
        np.testing.assert_equal(weights[index], Fraction(-1924498159030583289, 68719476736))
        np.testing.assert_array_equal(result.spin_sign[index], [1, -1])
        np.testing.assert_equal(result.sign[index], -1)
        signed_weight = result.sign[index] * np.exp(result.logabs[index])
        with np.testing.assert_raises(AssertionError):
            assert signed_weight >= 0

    def test_rejects_asymmetric_hopping(self):
        with np.testing.assert_raises(ValueError):
            field_weights(np.triu(TRIANGLE), np.ones((1, 3, 3)))

    def test_rejects_non_ising_fields(self):
        with np.testing.assert_raises(ValueError):
            field_weights(TRIANGLE, np.zeros((1, 3, 3)))
