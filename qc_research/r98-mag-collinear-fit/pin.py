"""Exact synthetic square-lattice reference using unordered site pairs."""

import json
from fractions import Fraction
from itertools import combinations, product
from statistics import mean

GENERATING = (Fraction(-7), Fraction(5, 4), Fraction(-3, 8))


def counts(spins):
    """Count parallel and antiparallel pairs by minimum-image squared distance."""
    side = len(spins)
    parallel = [0, 0]
    antiparallel = [0, 0]
    for (i, j), (k, m) in combinations(product(range(side), repeat=2), 2):
        dx, dy = abs(i - k), abs(j - m)
        distance2 = min(dx, side - dx) ** 2 + min(dy, side - dy) ** 2
        if distance2 in (1, 2):
            tally = parallel if spins[i][j] == spins[k][m] else antiparallel
            tally[distance2 - 1] += 1
    return {
        "parallel": parallel,
        "antiparallel": antiparallel,
        "sums": [p - a for p, a in zip(parallel, antiparallel, strict=True)],
    }


def invert(f, n, s, bonds):
    """Invert FM, Néel and stripe means for equal shell multiplicities."""
    return (f + n + 2 * s) / 4, (f - n) / (2 * bonds), (f + n - 2 * s) / (4 * bonds)


def reference():
    """Generate all cell energies in meV and invert the training classes only."""
    patterns = {
        "fm": lambda i, j: 1,
        "neel": lambda i, j: (-1) ** (i + j),
        "rows": lambda i, j: (-1) ** i,
        "columns": lambda i, j: (-1) ** j,
        "axial": lambda i, j: -1 if (i, j) in ((0, 0), (0, 1)) else 1,
        "diagonal": lambda i, j: -1 if (i, j) in ((0, 0), (1, 1)) else 1,
    }
    records = {}
    for name, spin in patterns.items():
        row = counts([[spin(i, j) for j in range(4)] for i in range(4)])
        b1, b2 = row["sums"]
        for p, a in zip(row["parallel"], row["antiparallel"], strict=True):
            assert p + a == 32
        e0, j1, j2 = GENERATING
        row["clean"] = e0 + j1 * b1 + j2 * b2
        records[name] = row

    assert records["fm"]["sums"] == [32, 32]
    assert records["neel"]["sums"] == [-32, 32]
    assert records["rows"]["sums"] == records["columns"]["sums"] == [0, -32]

    training = []
    for name, noise in zip(
        ("fm", "fm", "neel", "neel", "rows", "columns"),
        (3, -1, -2, -4, 2, 6),
        strict=True,
    ):
        training.append(records[name]["clean"] + Fraction(noise, 100))
    means = [mean(training[i : i + 2]) for i in (0, 2, 4)]
    parameters = invert(*means, bonds=32)
    sse = sum((energy - means[i // 2]) ** 2 for i, energy in enumerate(training))

    e0, j1, j2 = parameters
    for name, noise in (("axial", 1), ("diagonal", -2)):
        row = records[name]
        b1, b2 = row["sums"]
        row["observed"] = row["clean"] + Fraction(noise, 100)
        row["predicted"] = e0 + j1 * b1 + j2 * b2
        row["error"] = row["predicted"] - row["observed"]
    return {
        "patterns": records,
        "generating": GENERATING,
        "training": training,
        "parameters": parameters,
        "sse": sse,
    }


if __name__ == "__main__":
    print(json.dumps(reference(), default=float, allow_nan=False))
