"""Report adjacent changes in silicon gaps along each measured scan line."""

import csv
import json
from decimal import Decimal, InvalidOperation
from itertools import groupby, pairwise
from math import isfinite
from operator import itemgetter
from pathlib import Path

SCAN = Path(__file__).resolve().parents[1] / "fixtures" / "scan.csv"
LOW_Z = Decimal("0.5")
GAPS = ("ks_eV", "linearized_QP_eV")


def _sweep(points, fixed, variable, unit):
    steps = []
    singletons = []
    for _, group in groupby(points, key=itemgetter(fixed)):
        line = list(group)
        if len(line) == 1:
            singletons.append([line[0]["bands"], line[0]["cutoff_Ry"]])
        for low, high in pairwise(line):
            dx = high[variable] - low[variable]
            delta = {gap: high[gap] - low[gap] for gap in GAPS}
            slope = {gap: change / dx for gap, change in delta.items()}
            if not all(map(isfinite, (*delta.values(), *slope.values()))):
                raise ValueError(f"nonfinite change along {variable}")
            steps.append(
                {
                    "low": [low["bands"], low["cutoff_Ry"]],
                    "high": [high["bands"], high["cutoff_Ry"]],
                    "delta": delta,
                    "slope": slope,
                    "low_weight": low["low_weight"] or high["low_weight"],
                }
            )
    return {"slope_unit": unit, "steps": steps, "singletons": singletons}


def report(lines):
    """Read CSV lines and return a JSON-ready report keyed by the varying coordinate."""
    reader = csv.DictReader(lines)
    fields = ("bands", "cutoff_Ry", *GAPS, "min_Z")
    if any((reader.fieldnames or []).count(name) != 1 for name in fields):
        raise ValueError("expected one column per scan field")
    points = {}
    for row in reader:
        try:
            bands = int(row["bands"])
            cutoff = float(row["cutoff_Ry"])
            gaps = {gap: float(row[gap]) for gap in GAPS}
            z = Decimal(row["min_Z"])
            if not z.is_finite() or not 0 < z <= 1:
                raise ValueError("min_Z must be in (0, 1]")
            low_weight = z < LOW_Z
            # Parse the text for JSON too, since Decimal ignores misplaced underscores.
            weight = float(row["min_Z"])
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise ValueError(f"invalid scan value at line {reader.line_num}") from exc
        if bands <= 0 or cutoff <= 0 or not all(map(isfinite, (cutoff, *gaps.values()))):
            raise ValueError(f"invalid scan value at line {reader.line_num}")
        if (bands, cutoff) in points:
            raise ValueError(f"duplicate scan point {(bands, cutoff)}")
        points[bands, cutoff] = {
            "bands": bands,
            "cutoff_Ry": cutoff,
            **gaps,
            "min_Z": weight,
            "low_weight": low_weight,
        }
    if not points:
        raise ValueError("empty scan")

    by_band = sorted(points.values(), key=itemgetter("bands", "cutoff_Ry"))
    by_cutoff = sorted(points.values(), key=itemgetter("cutoff_Ry", "bands"))
    return {
        "low_weight_below": float(LOW_Z),
        "gap_unit": "eV",
        "points": by_band,
        "bands": _sweep(by_cutoff, "cutoff_Ry", "bands", "eV/band"),
        "cutoff_Ry": _sweep(by_band, "bands", "cutoff_Ry", "eV/Ry"),
    }


if __name__ == "__main__":
    with SCAN.open(newline="") as scan:
        print(json.dumps(report(scan), allow_nan=False))
