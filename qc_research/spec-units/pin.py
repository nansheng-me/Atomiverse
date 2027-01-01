"""Independent CODATA 2018 reference for spectrum exports. Print one JSON object per channel."""

import csv
import hashlib
import io
import json
from decimal import Decimal, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYTIC = b"line,energy\nzero,0\nunit,1\nfraction,0.125\n"
HARTREE = Decimal("4.3597447222071e-18")
CHARGE = Decimal("1.602176634e-19")
PLANCK = Decimal("6.62607015e-34")
LIGHT = Decimal(299792458)


def reference(data, source, id_columns, column, unit, channel):
    """Convert original decimal tokens through SI joules, independently of the export factors."""
    with localcontext() as ctx:
        ctx.prec = 50
        joule = {"Ha": HARTREE, "eV": CHARGE, "cm^-1": 100 * PLANCK * LIGHT}
        ids = []
        positions = {name: [] for name in joule}
        for row in csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")):
            ids.append([row[key] for key in id_columns])
            energy = Decimal(row[column]) * joule[unit]
            for name, scale in joule.items():
                positions[name].append(float(energy / scale))
        return {
            "schema": 1,
            "source": source,
            "sha256": hashlib.sha256(data).hexdigest(),
            "id_columns": list(id_columns),
            "line_ids": ids,
            "column": column,
            "unit": unit,
            "channel": channel,
            "edition": "CODATA 2018",
            "eV_per_Ha": float(HARTREE / CHARGE),
            "cm^-1_per_eV": float(CHARGE / joule["cm^-1"]),
            "positions": positions,
        }


def pins():
    """Include two tabulated one-Hartree checks and both columns of each fixture."""
    anchor = reference(ANALYTIC, "analytic.csv", ("line",), "energy", "Ha", "analytic")
    for unit, tabulated in (("eV", 27.211386245988), ("cm^-1", 219474.63136320)):
        if abs(anchor["positions"][unit][1] / tabulated - 1) > 5e-14:
            raise ValueError(f"CODATA 2018 Hartree anchor mismatch in {unit}")
    yield anchor
    isotope = "fixtures/isotopes.csv"
    modes = (ROOT / isotope).read_bytes()
    for label in ("H", "D"):
        yield reference(modes, isotope, ("mode",), f"{label}_cm-1", "cm^-1", label)
    scan = "fixtures/scan.csv"
    roots = (ROOT / scan).read_bytes()
    for spin in ("singlet", "triplet"):
        yield reference(roots, scan, ("bands", "cutoff_Ry"), f"{spin}_TDA_eV", "eV", spin)


if __name__ == "__main__":
    for record in pins():
        print(json.dumps(record, allow_nan=False))
