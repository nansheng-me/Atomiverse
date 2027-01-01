"""Exact CPU regression against the independent Cartesian-product pin."""

import json
import unittest
from pathlib import Path

import numpy as np
from basis import TransitionBasis

REFERENCE = json.loads(Path(__file__).with_name("reference.json").read_text())
CASES = REFERENCE["cases"]


def check_rows(basis, rows):
    """Require each direction to agree with the pin before checking compositions."""
    assert basis.size == len(rows)
    for position, (p, k, i, a) in enumerate(rows):
        assert p == position
        triple = (k, i, a)
        decoded = basis.transition(p)
        encoded = basis.index(*triple)
        assert decoded == triple, f"wrong transition at position {p}"
        assert encoded == p, f"wrong index for {triple}"
        assert type(encoded) is int
        assert all(type(value) is int for value in decoded)
        assert basis.index(*decoded) == p
        assert basis.transition(encoded) == triple


class TestTransitionBasis(unittest.TestCase):
    def test_pinned_layout(self):
        assert REFERENCE["atol"] == REFERENCE["rtol"] == 0
        assert set(CASES) == {"gamma", "singleton", "ragged"}
        for name, case in CASES.items():
            with self.subTest(case=name):
                basis = TransitionBasis(case["counts"])
                check_rows(basis, case["rows"])
                expected = set()
                for k, (occupied, empty) in enumerate(case["counts"]):
                    start = len(expected)
                    expected.update((k, i, a) for i in range(occupied) for a in range(occupied, occupied + empty))
                    assert basis.transition(start) == (k, 0, occupied)
                    assert basis.transition(len(expected) - 1) == (k, occupied - 1, occupied + empty - 1)
                assert basis.size == len(expected)
                assert {basis.transition(p) for p in range(basis.size)} == expected
                assert {basis.index(*triple) for triple in expected} == set(range(basis.size))

    def test_rejects_occupied_fastest_order(self):
        case = CASES["gamma"]
        basis = TransitionBasis(case["counts"])
        check_rows(basis, case["rows"])
        permuted = sorted(case["rows"], key=lambda row: (row[3], row[2]))
        wrong = [[p, *row[1:]] for p, row in enumerate(permuted)]
        with np.testing.assert_raises_regex(AssertionError, "^wrong transition at position 1$"):
            check_rows(basis, wrong)

    def test_counts_are_an_immutable_snapshot(self):
        counts = [[2, 3]]
        basis = TransitionBasis(counts)
        counts[0][0] = 1
        assert basis.counts == ((2, 3),)
        assert basis.size == 6
        with np.testing.assert_raises(AttributeError):
            basis.counts = ((1, 3),)

    def test_wide_integer_arithmetic(self):
        count = np.int64(2**32)
        basis = TransitionBasis([(count, count), (1, 1)])
        assert type(basis.size) is int
        assert basis.size == 2**64 + 1
        last = basis.index(np.int32(0), count - 1, 2 * count - 1)
        assert type(last) is int
        assert last == 2**64 - 1
        assert basis.transition(np.uint64(last)) == (0, 2**32 - 1, 2**33 - 1)
        assert basis.transition(2**64) == (1, 0, 1)

    def test_invalid_counts(self):
        for counts in ([], [()], [(1,)], [(1, 2, 3)], [(0, 1)], [(1, 0)], [(-1, 2)], [(1, -2)]):
            with self.subTest(counts=counts), np.testing.assert_raises(ValueError):
                TransitionBasis(counts)
        for counts in (None, [1], [None], ["12"], [b"12"], [{1, 2}], [(1, 1), {1: 2, 3: 4}], {(1, 2)}):
            with self.subTest(counts=counts), np.testing.assert_raises(TypeError):
                TransitionBasis(counts)

    def test_noninteger_inputs(self):
        basis = TransitionBasis([(1, 1), (1, 1)])
        for bad in (True, False, np.bool_(True), 1.0, 0.5, "1", None):
            with self.subTest(value=bad):
                for pair in ((bad, 1), (1, bad)):
                    with np.testing.assert_raises(TypeError):
                        TransitionBasis([pair])
                for triple in ((bad, 0, 1), (0, bad, 1), (0, 0, bad)):
                    with np.testing.assert_raises(TypeError):
                        basis.index(*triple)
                with np.testing.assert_raises(TypeError):
                    basis.transition(bad)

    def test_index_bounds(self):
        basis = TransitionBasis([(2, 3), (1, 2)])
        for triple in ((-1, 0, 1), (2, 0, 1), (0, -1, 2), (0, 2, 2), (0, 0, -1), (0, 0, 1), (0, 0, 5), (1, 1, 2)):
            with self.subTest(triple=triple), np.testing.assert_raises(IndexError):
                basis.index(*triple)

    def test_position_bounds(self):
        basis = TransitionBasis([(2, 3), (1, 2)])
        for p in (-1, basis.size, basis.size + 1):
            with self.subTest(p=p), np.testing.assert_raises(IndexError):
                basis.transition(p)
