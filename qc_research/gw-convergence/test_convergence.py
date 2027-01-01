"""Check the CPU report against measured rows, independent edges and dense G0W0."""

import csv
import io
import json
import unittest
from math import isclose, isfinite
from random import Random

import numpy as np
from convergence import SCAN, report
from numpy.testing import assert_equal, assert_raises_regex
from pin import TOLERANCES, dense_reference, scan_reference

HEADER = "bands,cutoff_Ry,ks_eV,linearized_QP_eV,min_Z\n"


def check_scan(actual, reference):
    """Check edges first so a corrupted input gap identifies an affected comparison."""
    edges = {(e["axis"], tuple(e["low"]), tuple(e["high"])): e for e in reference["edges"]}
    for axis in ("bands", "cutoff_Ry"):
        for step in actual[axis]["steps"]:
            key = (axis, tuple(step["low"]), tuple(step["high"]))
            expected = edges.pop(key)
            assert_equal(step["low_weight"], expected["low_weight"], err_msg=f"edge warning {key}")
            for quantity in ("delta", "slope"):
                for i, gap in enumerate(("ks_eV", "linearized_QP_eV")):
                    value = step[quantity][gap]
                    target = expected[quantity][i]
                    if not isfinite(value) or not isclose(value, target, rel_tol=0, abs_tol=1e-12):
                        raise AssertionError(f"{gap} {quantity} at {key}: {value} vs {target}")
                    assert_equal(np.sign(value), np.sign(target), err_msg=f"{gap} {quantity} sign at {key}")
    assert_equal(edges, {})

    points = {tuple(p["key"]): p for p in reference["points"]}
    for point in actual["points"]:
        key = point["bands"], point["cutoff_Ry"]
        expected = points.pop(key)
        assert_equal(point["low_weight"], expected["low_weight"], err_msg=f"point warning {key}")
        for name in ("ks_eV", "linearized_QP_eV", "min_Z"):
            np.testing.assert_allclose(point[name], expected[name], rtol=0, atol=1e-12, equal_nan=False)
    assert_equal(points, {})


class TestConvergence(unittest.TestCase):
    def test_silicon_scan(self):
        with SCAN.open(newline="") as stream:
            result = json.loads(json.dumps(report(stream), allow_nan=False))
        reference = scan_reference()
        check_scan(result, reference)
        assert_equal(len(result["points"]), 7)
        assert_equal(len(result["bands"]["steps"]), 4)
        assert_equal(len(result["cutoff_Ry"]["steps"]), 3)
        assert_equal(result["bands"]["singletons"], [[12, 20]])
        assert_equal(result["cutoff_Ry"]["singletons"], [[16, 16], [20, 16]])
        assert_equal(result["gap_unit"], "eV")
        assert_equal(result["bands"]["slope_unit"], "eV/band")
        assert_equal(result["cutoff_Ry"]["slope_unit"], "eV/Ry")
        assert_equal(result["low_weight_below"], 0.5)
        flagged = [(p["bands"], p["cutoff_Ry"]) for p in result["points"] if p["low_weight"]]
        assert_equal(flagged, [(12, 12), (12, 16), (12, 20), (16, 16), (20, 16)])

    def test_dense_silicon(self):
        assert_equal(TOLERANCES, {"scan": 1e-12, "dense_eV": 1e-8, "dense_Z": 1e-9, "rtol": 0})
        dense = dense_reference(scan_reference()["points"])
        with SCAN.open(newline="") as stream:
            row = next(p for p in report(stream)["points"] if (p["bands"], p["cutoff_Ry"]) == (12, 12))
        for name in ("ks_eV", "linearized_QP_eV", "min_Z"):
            atol = 1e-9 if name == "min_Z" else 1e-8
            np.testing.assert_allclose(row[name], dense[name], atol=atol, rtol=0, equal_nan=False)

    def test_permutation(self):
        header, *lines = SCAN.read_text().splitlines()
        original = report([header, *lines])
        Random(42).shuffle(lines)
        assert_equal(report([header, *lines]), original)

    def test_threshold_and_nonuniform_spacing(self):
        result = report([HEADER, "8,10,2,3,0.49", "8,12.5,2,2,0.5", "8,18,2,2,1"])
        assert_equal([p["low_weight"] for p in result["points"]], [True, False, False])
        first, second = result["cutoff_Ry"]["steps"]
        assert_equal(first["low_weight"], True)
        assert_equal(first["slope"]["linearized_QP_eV"], -0.4)
        assert_equal(second["low_weight"], False)
        assert_equal(second["slope"]["linearized_QP_eV"], 0)
        assert_equal(result["bands"]["steps"], [])
        assert_equal(result["bands"]["singletons"], [[8, 10], [8, 12.5], [8, 18]])

    def test_weight_before_float_rounding(self):
        result = report([HEADER, "8,12,2,3,0.49999999999999999", "12,12,2,2,0.5"])
        assert_equal([p["low_weight"] for p in result["points"]], [True, False])
        assert_equal(result["bands"]["steps"][0]["low_weight"], True)

    def test_invalid_scan(self):
        with assert_raises_regex(ValueError, "duplicate"):
            report([HEADER, "8,12,1,1,1", "8,12.0,2,2,1"])
        with assert_raises_regex(ValueError, "empty"):
            report([HEADER])
        with assert_raises_regex(ValueError, "column"):
            report([HEADER.replace("ks_eV", "min_Z")])
        invalid_weights = ["0", "1.01", "1.00000000000000001", "0._4"]
        for i, invalid in enumerate((["0", "1.5"], ["0", "-1"], [], [], invalid_weights)):
            for value in [*invalid, "", "nan", "-inf", "inf"]:
                fields = ["8", "12", "2", "3", "0.8"]
                fields[i] = value
                with self.subTest(i=i, value=value), assert_raises_regex(ValueError, "invalid scan value"):
                    report([HEADER, ",".join(fields)])

    def test_nonfinite_difference(self):
        with assert_raises_regex(ValueError, "nonfinite change"):
            report([HEADER, "8,12,-1e308,2,1", "8,16,1e308,2,1"])

    def test_corrupt_gap(self):
        reference = scan_reference()
        lines = SCAN.read_text().splitlines()
        check_scan(report(lines), reference)
        rows = list(csv.DictReader(lines))
        row = next(r for r in rows if (r["bands"], r["cutoff_Ry"]) == ("12", "16"))
        row["linearized_QP_eV"] = str(float(row["linearized_QP_eV"]) + 0.01)
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
        stream.seek(0)
        with assert_raises_regex(AssertionError, r"linearized_QP_eV delta .*\(8, 16\.0\).*\(12, 16\.0\)"):
            check_scan(report(stream), reference)

    def test_suppressed_warning(self):
        reference = scan_reference()
        with SCAN.open(newline="") as stream:
            result = report(stream)
        check_scan(result, reference)
        point = next(p for p in result["points"] if (p["bands"], p["cutoff_Ry"]) == (12, 16))
        point["low_weight"] = False
        with assert_raises_regex(AssertionError, r"point warning \(12, 16\.0\)"):
            check_scan(result, reference)
