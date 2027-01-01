# MP2 integral layout on the CPU

`layout.ovov(eri, occ_left, vir_left, occ_right, vir_right)` simulates a
rotated GEMM layout in NumPy. It returns the full, unantisymmetrized
chemist block `G[i,a,j,b]` as a Fortran-contiguous FP64 array. The AO
tensor must be full and real, with shape `(n,n,n,n)`. Supply four real
AO-by-MO matrices with positive widths `(u,v,w,x)`. All dimensions must
be nonzero and all inputs finite. Dimensionless coefficients preserve
the energy unit of the integrals.

Run this restricted example from the worktree root in Bash. It uses the
same occupied and virtual columns for both orbital pairs.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/gpu-mp2-layout "$py" -B - <<'PY'
import numpy as np
from layout import ovov

eri = np.zeros((5,) * 4)
eri[1, 2, 0, 4] = 2.0
coeff = np.eye(5)
occ, vir = coeff[:, :2], coeff[:, 2:]
g = ovov(eri, occ, vir, occ, vir)
assert g.shape == (2, 3, 2, 3) and g.flags.f_contiguous
assert g[1, 0, 0, 2] == 2.0
PY
"$py" -B qc_research/gpu-mp2-layout/pin.py
bash qc_research/check.sh gpu-mp2-layout
```

## Rotation and cost

For coefficient blocks I, A, J and B, the target is

```text
G[i,a,j,b] = sum(p,q,r,s) E[p,q,r,s] I[p,i] A[q,a] J[r,j] B[s,b].
```

Flatten the three spectator axes of the current tensor into a single
index t. Multiplication gives `Y[t,k] = sum(d) X[d,t] C[d,k]`.
Restoring the spectator axes in the same order appends k and exposes
the next AO index. The four products therefore have axes

```text
(p,q,r,s) -> (q,r,s,i) -> (r,s,i,a) -> (s,i,a,j) -> (i,a,j,b).
```

A row-major AO input uses row-major views for the first product. The
second reshape packs that reduced result in column-major order. For
strided AO data the initial conversion packs once. Column-major input
stays column-major throughout. No final permutation is needed. The
final strides in elements are 1, u, uv and uvw, so the address is
`i + u*(a + v*(j + w*b))` in doubles from the buffer start.

The products take `n^4 u + n^3 uv + n^2 uvw + n uvwx` multiply-adds.
The four output sizes in doubles are `n^3 u`, `n^2 uv`, `n uvw` and
`uvwx`. Only the requested orbital columns enter these products.
The full AO tensor still costs quartic storage. This CPU simulation
does not handle packed symmetry or complex orbitals, compute MP2 energies,
or exercise GPU hardware.

## Independent checks

The pin prints one JSON line per case with nested values in logical
`i,a,j,b` order. Each element uses a scalar four-index sum with
`math.fsum`, generalizing `Input::integral` in
[the MP2 device test](../../tests/cuda/scf/internal/test_mp2_device.cu).
PySCF 2.15.1 cross-checks the same elements with
`pyscf/ao2mo/incore.py` function `general` and `compact=False`. Full AO
input takes the `pyscf/lib/numpy_helper.py` einsum path and retains
asymmetry. In `pyscf/mp/mp2.py`, `_make_eris` supplies the restricted
blocks and `kernel` reads this orbital order before forming amplitudes.

The tests check every element and physical offset for row-major,
column-major and sliced inputs. The asymmetric (2,3,1,4) and restricted
(2,3,2,3) cases use five AOs and bounded entries in [-1,1]. The absolute
tolerance is 1e-12 for FP64 summation order, with zero relative tolerance
and no NaN matches. The integer impulse requires exact agreement with
twice the outer product of the selected rows, following
[the unequal-block test](../../tests/cpu/scf/internal/test_ao2mo.cpp).
The negative control reads the same asymmetric buffer in row-major order
without changing its shape. A finite maximum error above 1e-8 and failure
of the same numerical assertion are both required.
