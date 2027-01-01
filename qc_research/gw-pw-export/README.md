# Certify a plane-wave band export on CPU

Use this research example to check that complex eigenpairs survive a text
export at one Bloch wave vector. Supply the basis, orthorhombic cell,
Cartesian wave vector and frozen local potential independently of the file.

## Run from the worktree root in Bash

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/gw-pw-export/pin.py
bash qc_research/check.sh gw-pw-export
PYTHONPATH=qc_research/gw-pw-export "$py" -B - <<'PY'
from io import StringIO

import numpy as np
from pin import dense
from pw_export import FrozenPW, write_bands
from scipy.linalg import eigh

modes = [(h, 0, 0) for h in range(-8, 8)]
lengths = (2 * np.pi, 1, 1)
potential = {(0, 0, 0): -0.2, (1, 0, 0): 0.15 - 0.2j, (-1, 0, 0): 0.15 + 0.2j}
model = FrozenPW(modes, lengths, (0.17, 0, 0), potential)
energies, columns = eigh(dense())
stream = StringIO()
write_bands(stream, np.prod(lengths), modes, energies[:2], columns[:, :2])
stream.seek(0)
print(model.certify(stream))
PY
```

The certificate lists energies in Ha, absolute squared-norm defects, maximum
off-diagonal overlap (zero for one band) and residual norms in Ha. The two
energies should be approximately −0.385487956645 and 0.195133838999 Ha.
Invalid records or failed checks raise `ValueError`. To inspect an export
without certifying it, `read_bands(stream)` returns volume, row labels,
energies and the complex coefficient matrix in file order.

## One record per text stream

The layout follows [the probe](../fixtures/probe.cpp#L46-L71), with 17
significant digits for real numbers. Line one holds volume Ω in bohr³,
band count B and mode count N. Line two holds B real Hartree energies in column
order. Each of the next N rows starts with three signed 32-bit integer
indices and continues with B real/imaginary pairs.

Supply complete mode triples, cell lengths and wave vectors. A masked
component raises `ValueError` before export or model construction.
The writer checks the real scalar volume at the reader's float64 precision.
Overflow or underflow to zero raises `ValueError` before any text is written.
The writer also rejects complex energies, even in zero-dimensional object
arrays, and missing or nonfinite band values.
For NumPy `.flat` iterators, the writer and `FrozenPW.apply` check the
entire underlying array, including each object entry, before conversion.

`FrozenPW.apply` requires one row per mode and accepts any number of probe
columns. Missing, masked or nonfinite coefficients raise `ValueError`
before the Hamiltonian acts on the probes. Supply complex coefficients as
scalars. Both `write_bands` and `FrozenPW.apply` reject datetime and timedelta
values (including `NaT`), masked scalars in nested lists and records with
separate real and imaginary fields, even if only one field is masked.

All values must be finite, with 0 < B ≤ N and unique mode labels matching
the model. The volume must exactly match the positive volume computed from
the cell lengths in bohr. Permute labels and their rows together. A constant
phase per band is immaterial.

## What is checked

For integer triples g and lengths L, take G = 2πg/L componentwise. With k
in bohr⁻¹ the normalized waves exp(i(G+k)·r)/√Ω are orthonormal.
[The projection example](../fixtures/project.py#L15-L23) checks their Gram
matrix. In a nonorthogonal basis the metric would be C†SC, as in PySCF
2.15.1 `pbc/scf/khf.py::KSCF.get_bands` and
`pbc/scf/hf.py::eigh_with_canonical_orth`. Here S = I.

Supply Fourier coefficients in Ha keyed by integer triples, including both
members of each pair V(−q) = V(q)*. Each harmonic shifts a wave by q.
`FrozenPW.apply` uses the model's basis order and computes

    (HC)[g,b] = ½ |G+k|² C[g,b] + Σ_q V(q) C[g−q,b].

A missing row contributes zero, with no periodic wrap at the cutoff.
For the residual, let T = ½ |G+k|². Each diagonal factor is T + V(0) − ε[b].
If T cancels V(0), a unit column with no other couplings has residual
|ε[b]|. If T equals ε[b], its residual is |V(0)|. Rounding either sum
too early can turn a failing residual into zero.

Both operations use Knuth's TwoSum, which returns a rounded sum and the
roundoff lost in that addition. The action multiplies both parts by the
coefficient, adds each nonzero Fourier shift with TwoSum on the real and
imaginary parts, then restores the accumulated corrections. This also
preserves small terms when different modes cancel. The kinetic energies,
products and final norms still use floating-point arithmetic. This check
does not bound all rounding errors for ill-conditioned inputs.

Indexing the N modes and preparing the Q shifts costs O(N + NQ).
Applying H to all bands costs O(NB + NQB). Computing C†C costs O(NB²).
Storage is O(N + NQ + NB + B²). Certification reorders the reread rows,
keeps the exported energies and amplitudes unchanged and requires

- |c†c − 1| ≤ 10⁻⁸ for every column and |cᵢ†cⱼ| ≤ 10⁻⁸ for i ≠ j,
- ‖Hc − εc‖₂ < 10⁻⁷ Ha for every column, with all diagnostics finite.

The norm check follows [band certification](../../src/cpu/planewave/bands_dos.cpp#L86-L105).
The strict residual limit and Hartree energies follow the probe before
any conversion to Rydberg.

## Independent reference and limits

[The dense pin](pin.py) uses the [Davidson test problem](../../tests/cpu/planewave/internal/test_davidson.cpp#L33-L70)
with h from −8 to 7 and V(x) = −0.2 + 0.3 cos x + 0.4 sin x Ha.
Fourier integration gives diagonal ½(h+0.17)² − 0.2, subdiagonal
z = 0.15 − 0.2i and superdiagonal z*. SciPy's Hermitian dense solve
yields the two lowest pairs. The pin prints one JSON line including
versions and dense diagnostics. The [tests](test_pw_export.py) compare
energies, invariants and Hamiltonian actions with absolute tolerance
10⁻¹² in their respective units and zero relative tolerance. A separate
two-mode text record uses (a+d)/2 ± √(((a−d)/2)² + |z|²) for diagonal
entries a and d. Shifting one energy by 0.001 Ha leaves the Gram matrix
intact and gives a 0.001 Ha residual. Doubling a column leaves the
eigen-equation intact and gives a squared-norm defect of 3.

This CPU model excludes self-consistency, nonlocal projectors and GW
self-energies. It cannot reproduce the silicon probe's full Hamiltonian.
Certification checks the supplied pairs within the retained subspace.
It cannot establish completeness, band ordering or convergence in basis size.
