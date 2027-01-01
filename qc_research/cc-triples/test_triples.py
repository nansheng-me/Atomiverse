"""Exact integer checks for virtual triples (atol = rtol = 0)."""

import json
import unittest
from itertools import permutations
from math import comb
from pathlib import Path

from numpy.testing import assert_raises_regex
from pin import exhaustive_rows
from triples import multiplicity, virtual_triples


def assert_table(rows, expected):
    """Check each key and exact integer count against the ordered reference."""
    previous = None
    for (a, b, c, count), reference in zip(rows, expected, strict=True):
        key = (a, b, c)
        assert previous is None or previous < key, f"duplicate or unordered virtual triple {key}"
        previous = key
        assert key == tuple(reference[:3]), (key, reference)
        assert type(count) is int, key
        assert count == reference[3], f"{key}: expected {reference[3]}, got {count}"


class TestVirtualTriples(unittest.TestCase):
    def test_exhaustive_pins(self):
        pins = Path(__file__).with_name("pins.jsonl").read_text().splitlines()
        for v, line in zip((0, 1, 2, 3, 5), pins, strict=True):
            with self.subTest(v=v):
                pin = json.loads(line)
                assert pin == {"v": v, "rows": exhaustive_rows(v)}
                assert_table(virtual_triples(v), pin["rows"])

    def test_partition_of_ordered_triples(self):
        for v in range(11):
            with self.subTest(v=v):
                rows = list(virtual_triples(v))
                assert len(rows) == comb(v + 2, 3)
                assert sum(row[3] for row in rows) == v**3

    def test_multiplicity_in_any_order(self):
        for a, b, c, count in exhaustive_rows(3):
            for labels in permutations((a, b, c)):
                assert multiplicity(*labels) == count, labels

    def test_negative_virtual_count(self):
        with assert_raises_regex(ValueError, "nonnegative"):
            list(virtual_triples(-1))

    def test_wrong_pair_weight_is_detected(self):
        mutated = list(virtual_triples(3))
        mutated[mutated.index((2, 2, 0, 3))] = (2, 2, 0, 6)
        with assert_raises_regex(AssertionError, r"\(2, 2, 0\): expected 3, got 6"):
            assert_table(mutated, exhaustive_rows(3))
