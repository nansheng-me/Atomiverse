# Exchange between two local spin frames

This CPU research example counts the directed bond from site i to site j
once, with a positive sign. The spins are dimensionless classical unit
vectors. The exchange tensor and the energy are in meV.

## Change of coordinates

The columns of each orthogonal matrix Q are the site's spatial axes in
global coordinates. Spin is axial. Since
`(Q u) × (Q v) = det(Q) Q (u × v)`, its local-to-global map is
`A = sign(det Q) Q`. With global spins S and local spins `s = Aᵀ S`,

```text
E        = s_iᵀ J_local s_j = S_iᵀ J_global S_j
J_global = A_i J_local A_jᵀ
J_local  = A_iᵀ J_global A_j
```

Each A is orthogonal, so its transpose is its inverse. Reversing the bond
swaps the frames and spins and transposes J in either representation.
Keeping the full matrix preserves the antisymmetric exchange.

`exchange.to_global(local, q_i, q_j)` and
`exchange.to_local(global_tensor, q_i, q_j)` take finite real integer or
floating arrays of shape `(..., 3, 3)` with broadcastable leading axes.
Both return float64 arrays. Each frame must satisfy
`max |Qᵀ Q − I| ≤ 1e-12` and `||det Q| − 1| ≤ 1e-12`.
Invalid inputs raise `ValueError`. Both conversions retain the precision
of `longdouble` frames in the orthogonality check and matrix products.
Only the determinant calculation uses a float64 copy of a wider frame.
This avoids rounding the axes before rotating an isotropic tensor at
the float64 limit.
Pass a shared frame once for a batch of bonds. The work and output size
are linear in the number of bonds.

If any tensor entry exceeds a quarter of the float64 limit in magnitude,
both conversions divide the batch by four and restore the scale after
the second product. Orthogonal transformations preserve the Frobenius
norm, which is at most three times the largest absolute entry for a
3 × 3 tensor. Both conversions keep wider tensor entries through scaling
and use NumPy's `longdouble` for the scaled products. On platforms with
extended range, an input of `2e308` meV along the first axis can therefore
rotate into `1.2e308` and `1.6e308` meV components. If a final entry
overflows float64, the conversion raises `ValueError`.

## Offline example

Run from the worktree root with the research environment active.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-mag-exchange-gauge
"$py" -B "qc_research/$slug/pin.py"
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
import numpy as np
from exchange import to_global, to_local

qi = np.array([[3, -4, 0], [4, 3, 0], [0, 0, 5]]) / 5
qj = np.array([[13, 0, 0], [0, 5, -12], [0, 12, 5]]) / 13
local = [[2, -1, 3], [4, 1, -2], [-3, 5, 6]]
si = np.array([1, 2, -2]) / 3
sj = np.array([2, -2, 1]) / 3
tensor = to_global(local, qi, qj)
print(si @ tensor @ sj)  # 181/195 meV
qi[:, 0] *= -1
print(si @ to_global(local, qi, qj) @ sj)  # 2471/585 meV
updated = to_local(tensor, qi, qj)
np.testing.assert_allclose(to_global(updated, qi, qj), tensor, atol=1e-12, rtol=0)
PY
bash qc_research/check.sh "$slug"
```

## Independent check and limits

In `pin.py`, `areas` constructs the three oriented area vectors
`(b × c, c × a, a × b)` from frame columns `(a, b, c)`. For each site,
`probe` dots the global spin into those vectors, then sums the nine
weighted local pair products with exact Python `fractions.Fraction`
arithmetic. Bilinearity makes each Cartesian basis-pair energy one global
matrix entry. This calculation uses neither determinants nor the CPU
transform.

For the example above, the exact global tensors by rows are

```text
original axes, E = 181/195 meV
[[-130, -239,   1], [260,  -77, 18], [-195, -235,  450]] / 65 meV

first column of Q_i negated, same numerical J_local, E = 2471/585 meV
[[ 286,   -7,  17], [-52, -251,  6], [ 195,  235, -450]] / 65 meV
```

Holding the **physical bond** fixed instead requires multiplying the local
tensor on the left by `diag(1, −1, −1)` after this reflection. The energy
then remains 181/195 meV. The tests require two errors to fail the same
accuracy check. Omitting the local transpose on reversal gives −13/3 meV
for the original axes. Treating spin as polar gives −2471/585 meV for the
reflected axes with unchanged local entries.

The tests allow absolute float64 discrepancies of 1e-12 meV per entry
and energy, with zero relative tolerance on this input. A separate
overflow check uses a tensor that commutes with a common rotation.
The first product would reach 1.96 × 10³⁰⁸ meV. Both conversions must
recover each original entry within one float64 unit in the last place.

There is no sampling uncertainty. The model assumes a prescribed classical bilinear
coupling. These checks cannot determine that coupling from electronic
structure or quantify the effects of omitted interactions.
