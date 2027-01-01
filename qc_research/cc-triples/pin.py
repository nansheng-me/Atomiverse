"""Exhaustively count ordered virtual triples, independently of the CPU iterator."""

import json
from collections import Counter
from itertools import product


def exhaustive_rows(v: int) -> list[list[int]]:
    """Group every ordered triple by descending labels and return sorted rows."""
    counts = Counter(tuple(sorted(t, reverse=True)) for t in product(range(v), repeat=3))
    return [[*key, counts[key]] for key in sorted(counts)]


if __name__ == "__main__":
    for v in (0, 1, 2, 3, 5):
        print(json.dumps({"v": v, "rows": exhaustive_rows(v)}))
