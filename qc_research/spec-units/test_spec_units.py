"""Check serialized spectra against the standalone SI reference and exercise rejection paths."""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
from fixtures.bse.bse import EV
from pin import ANALYTIC, pins
from scipy.constants import value
from spectrum import SpectrumTable

RTOL = 5e-14
ROOT = Path(__file__).resolve().parents[1]


def check_record(actual, expected, data):
    """Compare the complete record, including provenance from trusted input bytes."""
    assert actual.keys() == expected.keys()
    assert actual["sha256"] == hashlib.sha256(data).hexdigest(), "source digest"
    for key in ("schema", "source", "id_columns", "line_ids", "column", "unit", "channel", "edition", "sha256"):
        assert actual[key] == expected[key], key
    assert actual["eV_per_Ha"] == EV
    assert actual["cm^-1_per_eV"] == value("electron volt-inverse meter relationship") / 100
    for key in ("eV_per_Ha", "cm^-1_per_eV"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=RTOL, atol=0, equal_nan=False)
    assert actual["positions"].keys() == expected["positions"].keys() == {"Ha", "eV", "cm^-1"}
    for unit, reference in expected["positions"].items():
        lines = np.asarray(actual["positions"][unit])
        assert lines.shape == (len(expected["line_ids"]),), unit
        assert np.isfinite(lines).all(), unit
        if unit == expected["unit"]:
            np.testing.assert_array_equal(lines, reference)
        np.testing.assert_allclose(lines, reference, rtol=RTOL, atol=0, equal_nan=False, err_msg=unit)


class TestSpectrum(unittest.TestCase):
    def test_export_against_si(self):
        tables = {
            "analytic.csv": (ANALYTIC, ("line",), {"analytic": ("energy", "Ha")}),
            "fixtures/isotopes.csv": (
                (ROOT / "fixtures/isotopes.csv").read_bytes(),
                ("mode",),
                {"H": ("H_cm-1", "cm^-1"), "D": ("D_cm-1", "cm^-1")},
            ),
            "fixtures/scan.csv": (
                (ROOT / "fixtures/scan.csv").read_bytes(),
                ("bands", "cutoff_Ry"),
                {"singlet": ("singlet_TDA_eV", "eV"), "triplet": ("triplet_TDA_eV", "eV")},
            ),
        }
        references = list(pins())
        assert [len(record["line_ids"]) for record in references] == [3, 3, 3, 7, 7]
        expected = iter(references)
        for source, (data, keys, channels) in tables.items():
            table = SpectrumTable(data, source=source, id_columns=keys)
            for channel, (column, unit) in channels.items():
                with self.subTest(source=source, channel=channel):
                    actual = json.loads(table.export(column, unit=unit, channel=channel))
                    check_record(actual, next(expected), data)

    def test_reject_corrupt_exports(self):
        table = SpectrumTable(ANALYTIC, source="analytic.csv", id_columns=("line",))
        text = table.export("energy", unit="Ha", channel="analytic")
        expected = next(pins())
        check_record(json.loads(text), expected, ANALYTIC)
        scaled = json.loads(text)
        scaled["positions"]["cm^-1"] = [100 * x for x in scaled["positions"]["cm^-1"]]
        with np.testing.assert_raises_regex(AssertionError, r"cm\^-1"):
            check_record(scaled, expected, ANALYTIC)
        for key, replacement, message in (
            ("sha256", "0" * 64, "source digest"),
            ("edition", "CODATA 2022", "edition"),
            ("line_ids", list(reversed(expected["line_ids"])), "line_ids"),
        ):
            altered = json.loads(text)
            altered[key] = replacement
            with np.testing.assert_raises_regex(AssertionError, message):
                check_record(altered, expected, ANALYTIC)

    def test_reject_bad_rows(self):
        for data, reason in (
            (b"id,x\na,1\na,2", "line IDs"),
            (b"id,x\n,1", "line IDs"),
            (b"id,x\na", "equal-length"),
            (b"id,x\na,1,2", "equal-length"),
            (b"id,x\n", "equal-length"),
            (b"id,x,x\na,1,2", "column names"),
        ):
            with self.subTest(data=data), np.testing.assert_raises_regex(ValueError, reason):
                SpectrumTable(data, source="lines.csv", id_columns=("id",))

    def test_reject_bad_values(self):
        for token in (b"nan", b"-inf", b"inf", b"1+2j"):
            table = SpectrumTable(b"id,x\na," + token, source="lines.csv", id_columns=("id",))
            with self.subTest(token=token), np.testing.assert_raises(ValueError):
                table.export("x", unit="eV", channel="test")
        huge = SpectrumTable(b"id,x\na,1e307", source="lines.csv", id_columns=("id",))
        with np.testing.assert_raises(FloatingPointError):
            huge.export("x", unit="Ha", channel="test")

    def test_parse_underflow_and_signed_zero(self):
        data = b"id,zero,tiny,negative\na,+0e-324,0,-1E-99999999999999999999\nb,-0.00E+12,1e-324,0\n"
        table = SpectrumTable(data, source="lines.csv", id_columns=("id",))
        zeros = json.loads(table.export("zero", unit="Ha", channel="test"))
        for lines in zeros["positions"].values():
            np.testing.assert_array_equal(lines, [0.0, 0.0])
            np.testing.assert_array_equal(np.signbit(lines), [False, True])
        for column in ("tiny", "negative"):
            with self.subTest(column=column), np.testing.assert_raises_regex(FloatingPointError, "underflow parsing"):
                table.export(column, unit="Ha", channel="test")

    def test_reject_bad_metadata(self):
        for source in ("/absolute.csv", "../outside.csv", ""):
            with self.subTest(source=source), np.testing.assert_raises_regex(ValueError, "relative"):
                SpectrumTable(ANALYTIC, source=source, id_columns=("line",))
        table = SpectrumTable(ANALYTIC, source="analytic.csv", id_columns=("line",))
        with np.testing.assert_raises_regex(ValueError, "expected Ha"):
            table.export("energy", unit="nm", channel="analytic")
        with np.testing.assert_raises_regex(ValueError, "channel"):
            table.export("energy", unit="Ha", channel="")
        with np.testing.assert_raises(ValueError):
            table.export("missing", unit="Ha", channel="analytic")
