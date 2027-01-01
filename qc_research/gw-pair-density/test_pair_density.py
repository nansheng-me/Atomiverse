"""Checks against signed lattice sums, Bloch waves and analytic identities."""

import json
import unittest
from itertools import product
from pathlib import Path

import numpy as np
from pair_density import pair_density
from pin import bloch_reference, direct

PINS = [json.loads(line) for line in Path(__file__).with_name("pins.jsonl").read_text().splitlines()]


def unpack(pairs):
    parts = np.asarray(pairs)
    return parts[..., 0] + 1j * parts[..., 1]


def check_density(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=False, strict=True)


class TestPairDensity(unittest.TestCase):
    def test_pinned_convolution(self):
        np.testing.assert_equal([row["name"] for row in PINS], ["single", "mixed"])
        for row in PINS:
            with self.subTest(case=row["name"]):
                h, k, g = row["H"], row["K"], row["G"]
                bra, ket = unpack(row["bra"]), unpack(row["ket"])
                expected = unpack(row["rho"])
                np.testing.assert_equal(np.isfinite(expected).all(), True)
                reference = np.empty_like(expected)
                for i, left in enumerate(bra):
                    for a, right in enumerate(ket):
                        values = direct(h, left, k, right)
                        reference[i, a] = [values.get(tuple(label), 0j) for label in g]
                check_density(reference, expected)
                check_density(pair_density(h, bra, k, ket, g, row["mesh"]), expected)
                check_density(pair_density(h, bra, k, ket, g, [8, 9, 7]), expected)

    def test_direct_unsigned_difference(self):
        h = np.array([[1, 0, 0]], dtype=np.uint8)
        k = np.zeros_like(h)
        rho = direct(h, [1j], k, [1])
        check_density(rho.get((-1, 0, 0), 0j), -1j)

    def test_direct_complex64_self_overlap(self):
        zero = [[0, 0, 0]]
        band = np.array([0.6 + 0.8j], dtype=np.complex64)
        expected = complex(abs(complex(band[0])) ** 2)
        check_density(direct(zero, band, zero, band)[0, 0, 0], expected)

    def test_finite_q_bloch_regression(self):
        row = PINS[1]
        args = row["H"], unpack(row["bra"]), row["K"], unpack(row["ket"]), row["G"], row["mesh"]
        bloch = bloch_reference(*args, row["k"], row["q"])
        check_density(bloch, unpack(row["rho"]))
        check_density(pair_density(*args), bloch)

    def test_single_mode_and_missing_conjugation(self):
        # Check every bin, including the positive and negative frequency tails.
        g = list(product(range(-2, 3), range(-2, 2), range(-1, 2)))
        h, k = [[-1, 1, 0]], [[0, 0, 1]]
        bra, ket = np.array([[1j]]), np.array([[1.0]])
        expected = np.zeros((1, 1, len(g)), dtype=complex)
        expected[0, 0, g.index((1, -1, 1))] = -1j
        check_density(pair_density(h, bra, k, ket, g, [5, 4, 3]), expected)

        # Pre-conjugating the single coefficient cancels conjugation of its amplitude.
        mutant = pair_density(h, bra.conj(), k, ket, g, [5, 4, 3])
        check_density(mutant, -expected)
        np.testing.assert_array_less(1.0, np.max(np.abs(mutant - expected)))
        with np.testing.assert_raises(AssertionError):
            check_density(mutant, expected)

    def test_unit_self_overlap(self):
        row = PINS[1]
        h, bra = row["H"], unpack(row["bra"])
        overlap = pair_density(h, bra, h, bra, [[0, 0, 0]], row["mesh"])
        check_density(overlap[:, :, 0].diagonal(), np.ones(len(bra), dtype=complex))

    def test_reversed_transition(self):
        row = PINS[1]
        h, k, g = row["H"], row["K"], np.asarray(row["G"])
        bra, ket = unpack(row["bra"]), unpack(row["ket"])
        mesh = [5, 7, 5]  # Both signs of the z boundary must be representable.
        forward = pair_density(h, bra, k, ket, g, mesh)
        reverse = pair_density(k, ket, h, bra, -g, mesh)
        check_density(reverse, forward.conj().swapaxes(0, 1))

    def test_aliasing_even_when_query_fits(self):
        for left, right in [(-1, 1), (1, -2)]:
            with self.subTest(left=left, right=right), np.testing.assert_raises_regex(ValueError, "alias"):
                pair_density([[left, 0, 0]], [[1]], [[right, 0, 0]], [[1]], [[0, 0, 0]], [4, 1, 1])

    def test_invalid_inputs(self):
        zero = [[0, 0, 0]]
        inputs = [zero, [[1]], zero, [[1]], zero, [4, 3, 2]]
        for index, invalid in [
            (0, [[2, 0, 0]]),
            (0, [[0.5, 0, 0]]),
            (0, [[0, 0]]),
            (1, [[np.nan]]),
            (1, [1]),
            (2, [[0, -2, 0]]),
            (3, [[1, 2]]),
            (3, [[complex(1, np.inf)]]),
            (4, [[0, 0, 1]]),
            (4, zero * 2),
            (5, [1, 2]),
            (5, [2, 0, 1]),
            (5, [2, 1, -1]),
            (5, [1.5, 2, 3]),
        ]:
            args = inputs.copy()
            args[index] = invalid
            with self.subTest(index=index, invalid=invalid), np.testing.assert_raises(ValueError):
                pair_density(*args)

    def test_duplicate_support(self):
        zero = [[0, 0, 0]]
        with np.testing.assert_raises_regex(ValueError, "duplicate"):
            pair_density(zero, [[1]], zero * 2, [[1, 2]], zero, [1, 1, 1])
