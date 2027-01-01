# Finite denominators for spatial coupled cluster

`cc_finite.update_amps(occupied, virtual, n1, n2)` runs the division stage
of one restricted, real, zero-shift update on the CPU. Supply nonempty
orbital energy vectors and finite numerators in Hartree. For `o` occupied
and `v` virtual orbitals the numerator shapes must be `(o, v)` and
`(o, o, v, v)`. The two dimensionless results are new NumPy float64
arrays of those shapes. The inputs stay unchanged. The caller supplies
the contractions and handles any convergence loop.

From the repository root, run this one-pair example in Bash.

```bash
set -euo pipefail
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/cc-finite "$py" -B - <<'PY'
from cc_finite import update_amps

t1, t2 = update_amps([-1.0], [1.0], [[1.0]], [[[[2.0]]]])
assert t1.item() == t2.item() == -0.5
PY
```

## Why one sum suffices

For occupied indices `i, j` and virtual indices `a, b`, use

```text
D1[i,a]     = occupied[i] - virtual[a]
D2[i,j,a,b] = D1[i,a] + D1[j,b]
T1 = N1 / D1                 T2 = N2 / D2
```

The divisions are elementwise. The minimum and maximum propagate NaNs
and expose either sign of infinity. Reject nonfinite extrema and any
nonnegative maximum. Let `m` be the most negative remaining gap.
Binary64 addition is monotone, so every ordered sum is at least the
rounded value of `m + m`. The spatial tensor includes the repeated pair
that attains it. All sums are strictly negative, so this single addition
detects every possible doubles overflow. This proof needs repeated pairs
and does not cover an antisymmetric tensor that excludes them.

Both ranks are checked before either division. A bad denominator raises
`ValueError` naming singles or doubles. Complex inputs, empty vectors,
wrong shapes and nonfinite numerators also raise `ValueError`. Tiny
negative gaps are allowed. Quotient overflow raises `FloatingPointError`
and underflow can round to zero.

The guard costs O(ov) time and storage. Validation and division cost
O(o²v²) time. The doubles numerator check scans one occupied slice at a
time with an O(ov²) Boolean mask. Broadcasting the two gaps writes all
ordered sums directly into the doubles result. Division overwrites those
sums in place and requires no exchange symmetry of the numerators. These costs
exclude results and any input conversions to binary64.

## Reproduce the checks

Run the scoped tests and generate the offline reference in Bash.

```bash
set -euo pipefail
bash qc_research/check.sh cc-finite
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/cc-finite/pin.py
```

The reference follows Hirata et al., J. Chem. Phys. **120**, 2581 (2004),
Eqs. 35–36, as used for the diagonal energy terms in PySCF 2.15.1
`pyscf/cc/rccsd.py`, `update_amps` (lines 43–143). Its final divisions are
unchecked. The independent rejection rule in `pin.py` checks scalar
binary64 differences and ordered sums with `math.isfinite` before forming
any quotient. For accepted cases it rounds exact rational quotients once.
Offline generation also compares every dense doubles denominator to
`pyscf/lib/numpy_helper.py`, `direct_sum("ia,jb->ijab", ...)` (lines
1157–1224). The script emits one JSON record, encoding exceptional inputs
as strings. The tests use the scalar reference without importing PySCF.

Each amplitude must be finite and agree within absolute tolerance
`1e-14` with zero relative tolerance. For binary64 maximum `M`, the gap
`-M/2` gives a finite self-sum of `-M`. Scaled numerators require both
amplitudes to equal `-1` exactly. At `-0.75 M` the self-sum overflows.
Rejections must identify the exact rank with zero calls to `np.divide`.

For the negative control, run this block with `TMPDIR` pointing to the
item's scratch directory. It removes only the doubles guard in a temporary
copy and requires both overflow cases to fail on premature division.
The original files remain untouched.

```bash
set -euo pipefail
test -d "${TMPDIR:?Set TMPDIR to the item scratch directory}"
source <(grep '^py=' qc_research/check.sh)
"$py" -B - <<'PY'
import subprocess
import sys
import tempfile
from pathlib import Path

source = Path("qc_research/cc-finite")
test = "test_cc_finite.TestUpdateAmps.test_doubles_overflow_before_singles_division"
with tempfile.TemporaryDirectory() as directory:
    scratch = Path(directory)
    for name in ("test_cc_finite.py", "pin.py"):
        (scratch / name).write_bytes((source / name).read_bytes())
    code = (source / "cc_finite.py").read_text()
    guard = '        if not np.isfinite(minimum + minimum):\n            raise ValueError("doubles denominator is nonfinite")\n'
    assert code.count(guard) == 1
    (scratch / "cc_finite.py").write_text(code.replace(guard, ""))
    run = subprocess.run([sys.executable, "-B", "-m", "unittest", test], cwd=scratch, capture_output=True, text=True)
    assert run.returncode == 1 and "FAILED (failures=2)" in run.stderr, run.stderr
    assert run.stderr.count("Expected 'divide' to not have been called") == 2, run.stderr
    print(run.stderr.splitlines()[-1])
PY
```
