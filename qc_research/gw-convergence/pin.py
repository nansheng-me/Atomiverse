"""Independent decimal adjacency pin and dense silicon G0W0 check."""

import csv
import json
from decimal import Decimal
from itertools import combinations
from math import isclose
from pathlib import Path

import numpy as np
from fixtures.bse.bse import EV
from fixtures.gw.gw import solve

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
TOLERANCES = {"scan": 1e-12, "dense_eV": 1e-8, "dense_Z": 1e-9, "rtol": 0}


def scan_reference():
    """Test every unordered pair for an intervening measurement on the same line."""
    with (FIXTURES / "scan.csv").open(newline="") as stream:
        reader = csv.reader(stream)
        columns = next(reader)
        keys = ("bands", "cutoff_Ry", "ks_eV", "linearized_QP_eV", "min_Z")
        indices = [columns.index(key) for key in keys]
        rows = [tuple(Decimal(row[i]) for i in indices) for row in reader]

    points = [
        {
            "key": [int(b), float(c)],
            "ks_eV": float(ks),
            "linearized_QP_eV": float(qp),
            "min_Z": float(z),
            "low_weight": 2 * z < 1,
        }
        for b, c, ks, qp, z in rows
    ]
    edges = []
    for a, b in combinations(rows, 2):
        varying = [i for i in (0, 1) if a[i] != b[i]]
        if len(varying) != 1:
            continue
        axis = varying[0]
        fixed = 1 - axis
        lo, hi = (a, b) if a[axis] < b[axis] else (b, a)
        if any(r[fixed] == lo[fixed] and lo[axis] < r[axis] < hi[axis] for r in rows):
            continue
        delta = [hi[i] - lo[i] for i in (2, 3)]
        edges.append(
            {
                "axis": keys[axis],
                "low": [int(lo[0]), float(lo[1])],
                "high": [int(hi[0]), float(hi[1])],
                "delta": list(map(float, delta)),
                "slope": [float(d / (hi[axis] - lo[axis])) for d in delta],
                "low_weight": 2 * min(lo[4], hi[4]) < 1,
            }
        )
    return {"points": points, "edges": edges}


def dense_reference(points):
    """Compare the candidate 12 Ry row to the archive, which has no cutoff metadata."""
    with np.load(FIXTURES / "si.npz", allow_pickle=False) as data:
        result = solve(data["eps"], data["eri"], data["nocc"], data["vxc"])
    if (result["n"], result["nocc"]) != (12, 4):
        raise ValueError("expected 12 bands and four occupied orbitals")
    candidate = next(p for p in points if p["key"] == [12, 12])
    dense = {
        "ks_eV": EV * result["min_gap_Ha"],
        "linearized_QP_eV": EV * result["linear_gap_fixed_occupations_Ha"],
        "min_Z": min(row["Z"] for row in result["orbitals"]),
    }
    for name, value in dense.items():
        expected = candidate[name]
        atol = TOLERANCES["dense_Z" if name == "min_Z" else "dense_eV"]
        if not isclose(value, expected, abs_tol=atol, rel_tol=TOLERANCES["rtol"]):
            raise ValueError(f"si.npz mismatch for {name}: {value} vs {expected}")
    return {"candidate": candidate["key"], "nocc": result["nocc"], **dense}


if __name__ == "__main__":
    reference = scan_reference()
    reference["dense"] = dense_reference(reference["points"])
    reference["sources"] = ["fixtures/scan.csv", "fixtures/si.npz", "fixtures/gw/gw.py", "fixtures/bse/bse.py"]
    reference["tolerances"] = TOLERANCES
    print(json.dumps(reference, allow_nan=False))
