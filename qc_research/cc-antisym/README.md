# Exchange symmetry of spin-orbital doubles

Use `defects(t2)` to check a dimensionless coupled-cluster doubles tensor
before packing or projection. It reads the original entries without changing
them. The five maxima in the returned `Defects` tuple identify which
exchange laws fail. Call `.assert_valid()` to raise `AssertionError` if any
maximum exceeds `1e-12` (absolute, inclusive, zero relative tolerance).

Run the example from the worktree root with the research interpreter.

```bash
set -euo pipefail
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/cc-antisym "$py" -B - <<'PY'
from antisym import defects
from pin import amplitudes

t2 = amplitudes()
errors = defects(t2)
errors.assert_valid()
print(errors)
t2[2, 0, 3, 1] *= -1
print(defects(t2).occupied)  # 1.125
PY
"$py" -B qc_research/cc-antisym/pin.py
bash qc_research/check.sh cc-antisym
```

## Observable and cost

Let \(T_{ijab}\) have occupied indices \(i,j\) and virtual indices \(a,b\).
Fermion anticommutation changes the sign under either single exchange.
Two exchanges restore the original sign. Equal indices within a pair
therefore force the amplitude to vanish.

| Field | Maximum absolute value over the indicated entries |
| --- | --- |
| `occupied` | \(T_{ijab}+T_{jiab}\) |
| `virtual` | \(T_{ijab}+T_{ijba}\) |
| `double` | \(T_{ijab}-T_{jiba}\) |
| `repeated_occupied` | \(T_{iiab}\) |
| `repeated_virtual` | \(T_{ijaa}\) |

The NumPy CPU implementation forms exchange views of the full array, then
reduces one occupied slice at a time. This includes partners in other
slices. Absolute values and diagonal checks reuse the same scratch array.
For \(o\) occupied and \(v\) virtual spin orbitals the work is
\(O(o^2v^2)\) and scratch space is \(O(ov^2)\).

## Independent reference and limits

The pin prints one JSON object. It evaluates
\(T_{ijab}=(2^i-2^j)(3^a-3^b)/128\) for labels 0 through 2 and 0 through 3,
respectively. Each factor is a two-row determinant with a column of ones.
Swapping the rows negates that factor. All these values are exact in binary64.
A scalar loop measures the five errors independently. Relabeling replaces
each index by its label in \(T_{p(i)p(j)q(a)q(b)}\) without a global sign.
The tests cover all 144 labelings, including damaged tensors. A symmetric
four-entry perturbation preserves double exchange while breaking both
single exchanges.

The sign convention agrees with PySCF 2.15.1 GCCSD
(`cc/gccsd.py` function `vector_to_amplitudes`, backed by
`cc/ccsd.py` functions `vector_to_amplitudes_s4` and `_unpack_4fold`).
Reconstructing from packed lower triangles would discard discrepancies in
other entries. Restricted spatial doubles have a different symmetry.
The model tests exchange only and makes no claim about CC convergence or energy.

This research check runs on CPU only. Supply an unmasked NumPy float64
array with shape `(o, o, v, v)` and positive dimensions. Strided and
read-only views work. Unsupported types raise `TypeError`. Bad shapes,
nonfinite amplitudes and exchange overflow raise `ValueError`.
