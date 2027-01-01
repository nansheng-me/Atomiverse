"""Export labelled spectral lines from one UTF-8 CSV snapshot on the CPU."""

import csv
import hashlib
import io
import json
from decimal import Decimal
from pathlib import PurePosixPath

import numpy as np
from fixtures.bse.bse import EV, real
from scipy.constants import value

_CM_PER_EV = value("electron volt-inverse meter relationship") / 100
_PER_EV = {"Ha": 1 / EV, "eV": 1.0, "cm^-1": _CM_PER_EV}


class SpectrumTable:
    """Parse and hash a labelled CSV once, retaining row order across channel exports."""

    def __init__(self, data: bytes, *, source: str, id_columns: tuple[str, ...]):
        """Use a relative source name and a unique tuple of key fields per row."""
        path = PurePosixPath(source)
        if not path.name or path.is_absolute() or ".." in path.parts or str(path) != source:
            raise ValueError("expected a relative source ID")
        reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
        header = next(reader, [])
        if not header or len(set(header)) != len(header) or not all(header):
            raise ValueError("expected distinct nonempty column names")
        if not id_columns or len(set(id_columns)) != len(id_columns):
            raise ValueError("expected distinct ID columns")
        indices = [header.index(key) for key in id_columns]
        rows = list(reader)
        if not rows or any(len(row) != len(header) for row in rows):
            raise ValueError("expected complete, equal-length columns")
        ids = [tuple(row[i] for i in indices) for row in rows]
        if any(not all(key) for key in ids) or len(set(ids)) != len(ids):
            raise ValueError("expected unique, nonempty line IDs")
        self._header = header
        self._rows = rows
        self._identity = {
            "source": source,
            "sha256": hashlib.sha256(data).hexdigest(),
            "id_columns": tuple(id_columns),
            "line_ids": ids,
        }

    def export(self, column: str, *, unit: str, channel: str) -> str:
        """Serialize a finite line column and its channel as one versioned JSON object.

        Raise FloatingPointError if parsing loses a nonzero value to zero
        or if unit conversion underflows or overflows.
        """
        if not isinstance(channel, str) or not channel.strip():
            raise ValueError("expected a channel name")
        index = self._header.index(column)
        lines = real(np.asarray([row[index] for row in self._rows], dtype=np.float64))
        # A nonzero significand can round to zero before NumPy scales the column.
        for i in np.flatnonzero(lines == 0):
            significand = self._rows[i][index].lower().partition("e")[0]
            if not Decimal(significand).is_zero():
                raise FloatingPointError(f"binary64 underflow parsing {column!r} at data row {i + 1}")
        if unit not in _PER_EV:
            raise ValueError("expected Ha, eV or cm^-1")
        positions = {}
        with np.errstate(over="raise", under="raise"):
            for target, factor in _PER_EV.items():
                values = lines if target == unit else lines * (factor / _PER_EV[unit])
                positions[target] = values.tolist()
        record = {
            "schema": 1,
            **self._identity,
            "column": column,
            "unit": unit,
            "channel": channel,
            "edition": "CODATA 2018",
            "eV_per_Ha": EV,
            "cm^-1_per_eV": _CM_PER_EV,
            "positions": positions,
        }
        return json.dumps(record, allow_nan=False)
