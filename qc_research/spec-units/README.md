# Spectral line positions and provenance

Use `SpectrumTable` on the CPU to export a column of signed line positions
in Hartree (`Ha`), electron volts (`eV`) and inverse centimetres (`cm^-1`).
From the worktree root in Bash, export the singlet TDA scan as follows.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
(
  cd qc_research
  PYTHONPATH=spec-units "$py" -B - <<'PY'
from pathlib import Path
from spectrum import SpectrumTable

source = Path("fixtures/scan.csv")
table = SpectrumTable(source.read_bytes(), source=source.as_posix(), id_columns=("bands", "cutoff_Ry"))
print(table.export("singlet_TDA_eV", unit="eV", channel="singlet"))
PY
)
```

## Reading the export

Each call returns a JSON string with `schema` set to 1. The `positions`
object contains three parallel arrays named by unit. Index each array by
the same row of `line_ids`, an ordered list of string tuples encoded as
arrays. Each tuple follows `id_columns` in order. For example, the first
scan key is `["12", "12"]`. Pair it with `channel` to distinguish singlet
and triplet lines. The isotope example uses a mode key and an H or D channel.

The table parses the UTF-8 CSV and hashes the same bytes once. Reuse it
for additional columns. Each record carries the relative POSIX `source`
ID, original byte `sha256` (including line endings), selected `column`,
declared `unit` and `channel`, `edition`, and the binary64 factors
`eV_per_Ha` and `cm^-1_per_eV`. Verify against trusted input bytes and
the intended column, unit and channel. The digest alone cannot establish
the physical meaning of caller-supplied labels.

Supply distinct headers, at least one complete row, unique nonempty keys
and finite real positions. Invalid inputs raise an exception. If a nonzero
CSV value such as `1e-324` Ha rounds to zero during binary64 parsing,
`export` raises `FloatingPointError`. Unit conversion also raises this
exception on overflow or underflow. Only the positions change units.
The exporter preserves row order, signed zeros and the input binary64 column.
It does no broadening, intensity conversion, state selection or electronic
structure calculation.

## Conversion and independent check

For each unit let its scale be the number of that unit per eV. The CPU
multiplies each input by the output scale divided by the input scale.
The Hartree scale is the reciprocal of `EV` in
[the BSE fixture](../fixtures/bse/bse.py) (27.211386245988 eV per Ha,
CODATA 2018). The inverse-centimetre scale is SciPy's
`electron volt-inverse meter relationship` divided by 100. This relation
uses exact SI constants. The vector operations follow the approach in
PySCF 2.15.1 `tdscf/rhf.py` (`analyze`). Its `data/nist.py` uses
an older Hartree factor and its printed energies are rounded. Conversion
and output storage are linear in the number of lines.

Run the standalone pin and the scoped regression from the worktree root.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/spec-units/pin.py
bash qc_research/check.sh spec-units
```

The [pin](pin.py) converts each decimal CSV token through joules with
50-digit arithmetic. From \(E=h\nu=hc/\lambda\), the joules per unit are
\(E_h=4.3597447222071\times10^{-18}\), \(e=1.602176634\times10^{-19}\)
and \(100hc\), respectively, with \(h=6.62607015\times10^{-34}\) J s
and \(c=299792458\) m/s. Multiply by the input factor and divide by each
output factor. The CODATA 2018 table (SciPy `constants/_codata.py`,
`txt2018`) independently gives 27.211386245988 eV and 219474.63136320
inverse centimetres per Hartree.

The five JSON Lines records cover zero, one and one eighth of a Hartree,
both [isotope](../fixtures/isotopes.csv) columns and both TDA columns of
the [scan](../fixtures/scan.csv). The regression compares all six directions
with relative tolerance `5e-14` and absolute tolerance zero, allowing for
rounding of tabulated constants and binary64 arithmetic. It checks finite
values, exact zero, IDs, order and provenance, and requires rejection of a
100-fold wavenumber error, a replaced digest, a wrong edition and reversed IDs.
