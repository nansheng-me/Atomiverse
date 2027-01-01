"""CPU checks against an offline full-space pin and analytic selection boundaries."""

import json
import math
import unittest
from itertools import pairwise
from pathlib import Path

import numpy as np
from selection import select_weights

ATOL = 1e-12


def compare(actual, expected):
    for key in ("cutoff", "alpha", "beta", "count"):
        assert actual[key] == expected[key], key
    for key in ("weights", "recovered", "missing"):
        assert np.isfinite(actual[key]).all(), key
        np.testing.assert_allclose(actual[key], expected[key], atol=ATOL, rtol=0, equal_nan=False, err_msg=key)
    assert actual["weights"].shape == (len(actual["alpha"]), len(actual["beta"]))
    assert actual["count"] == actual["weights"].size
    np.testing.assert_allclose(math.fsum(actual["weights"].flat), actual["recovered"], atol=ATOL, rtol=0)


class TestSelection(unittest.TestCase):
    def test_cas_four_projection_sweep(self):
        pin = json.loads(Path(__file__).with_name("pin.json").read_text())
        g = np.multiply.outer(pin["factor"], pin["factor"])
        projections = pin["projections"]
        cutoffs = [row["cutoff"] for row in projections]
        actual = select_weights(pin["h"], g, pin["coefficients"], pin["occ"], cutoffs)
        for row, expected in zip(actual, projections, strict=True):
            compare(row, expected)
        assert actual[0]["count"] == 1
        assert actual[-1]["alpha"] == actual[-1]["beta"] == pin["masks"]
        np.testing.assert_allclose(actual[-1]["recovered"], 1.0, atol=ATOL, rtol=0)
        for coarse, fine in pairwise(actual):
            for spin in ("alpha", "beta"):
                assert set(coarse[spin]) <= set(fine[spin])
            assert coarse["recovered"] <= fine["recovered"]
        assert actual[-1]["recovered"] > actual[0]["recovered"] + ATOL

        order = [3, 0, 6, 3, 1]
        shuffled = select_weights(pin["h"], g, -np.array(pin["coefficients"]), pin["occ"], [cutoffs[i] for i in order])
        for row, index in zip(shuffled, order, strict=True):
            compare(row, projections[index])

    def test_analytic_single_tie_and_negative_controls(self):
        h = np.array([[-0.75, -1.0], [-1.0, 0.75]])
        theta = 0.5 * math.atan2(-2 * h[0, 1], h[1, 1] - h[0, 0])
        orbital = np.array([math.cos(theta), math.sin(theta)])
        coefficients = np.outer(orbital, orbital)
        # |h10|/(2 N) for N=2. The orbital probabilities are 4/5 and 1/5.
        tie = 0.25
        below = math.nextafter(tie, 0.0)
        seed, full = select_weights(h, np.zeros((2,) * 4), coefficients, 1, [tie, below])
        expected = {
            "cutoff": tie,
            "alpha": [1],
            "beta": [1],
            "count": 1,
            "weights": [[16 / 25]],
            "recovered": 16 / 25,
            "missing": 9 / 25,
        }
        compare(seed, expected)
        compare(
            full,
            {
                "cutoff": below,
                "alpha": [1, 2],
                "beta": [1, 2],
                "count": 4,
                "weights": [[16 / 25, 4 / 25], [4 / 25, 1 / 25]],
                "recovered": 1.0,
                "missing": 0.0,
            },
        )

        # Simulate >= at the tie, holding the queried cutoff fixed.
        assert abs(full["recovered"] - expected["recovered"]) > ATOL
        with np.testing.assert_raises(AssertionError):
            compare({**full, "cutoff": tie}, expected)
        with np.testing.assert_raises(AssertionError):
            compare({**seed, "recovered": 1.0, "missing": 0.0}, expected)

    def test_diagonal_correction_and_spin_axis_order(self):
        # sum_j g[1,j,j,0] = 2, hence f10 = -1/2 and max |T10rs| = (2 - 1/2)/2.
        factor = np.array([[2, 1], [1, 0]])
        g = np.multiply.outer(factor, factor)
        coefficients = np.array([[0.6, 0.8], [0.0, 0.0]])
        coarse, fine = select_weights(np.zeros((2, 2)), g, coefficients, 1, [0.75, 0.625])
        assert coarse["count"] == 1
        np.testing.assert_allclose(fine["weights"], [[0.36, 0.64], [0, 0]], atol=ATOL, rtol=0)

    def test_partial_projection_keeps_full_space_addresses(self):
        # h has ground orbital (1, 1, 2)/sqrt(6) at zero energy. Only 0 -> 2
        # couples directly to the seed, so mask 2 is absent even at zero.
        h = [[2, 0, -1], [0, 2, -1], [-1, -1, 1]]
        orbital = np.array([1, 1, 2]) / math.sqrt(6)
        coefficients = np.outer(orbital, orbital)
        partial, seed = select_weights(h, np.zeros((3,) * 4), coefficients, 1, [0, 0.25])
        compare(
            partial,
            {
                "cutoff": 0,
                "alpha": [1, 4],
                "beta": [1, 4],
                "count": 4,
                "weights": [[1 / 36, 4 / 36], [4 / 36, 16 / 36]],
                "recovered": 25 / 36,
                "missing": 11 / 36,
            },
        )
        assert seed["count"] == 1

    def test_zero_cutoff_cannot_add_uncoupled_strings(self):
        row = select_weights(np.eye(2), np.zeros((2,) * 4), np.diag([0.0, 1.0]), 1, [0])[0]
        assert row["count"] == 1
        assert row["recovered"] == 0.0

    def test_reject_invalid_data(self):
        inputs = {
            "h": np.eye(2),
            "g": np.zeros((2,) * 4),
            "coefficients": np.diag([1.0, 0.0]),
            "occ": 1,
            "cutoffs": [0.0],
        }
        for key, values in {
            "h": [np.eye(2, 3), np.full((2, 2), np.inf), 1j * np.eye(2)],
            "g": [np.eye(2), np.full((2,) * 4, np.nan), np.zeros((2,) * 4, dtype=complex)],
            "coefficients": [np.ones(4), np.eye(2), np.diag([np.nan, 0]), np.diag([1j, 0])],
            "occ": [0, -1, 3, 1.5, True],
            "cutoffs": [[], 0.5, [[1]], [-0.1], [np.nan], [np.inf], [1j]],
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), np.testing.assert_raises(ValueError):
                    select_weights(**{**inputs, key: value})
