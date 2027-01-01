# Mixed canonical form of an open matrix product state

Use `mixed_canonical(sites, center)` to move the norm of an unnormalized state
to one site. This standalone CPU example uses NumPy. From the worktree root
with the research interpreter available, run

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/cas-canonical "$py" -B - <<'PY'
import numpy as np
from canonical import mixed_canonical
from pin import two_branch

out = mixed_canonical(two_branch(), center=2)
norm2 = np.vdot(out[2], out[2]).real
np.testing.assert_allclose(norm2, 13.0, atol=1e-12, rtol=0)
print(norm2)
PY
"$py" -B qc_research/cas-canonical/pin.py
bash qc_research/check.sh cas-canonical
```

## Contract and sweep

Pass a nonempty sequence of finite real or complex arrays in site order.
Each site has shape (left bond, physical dimension, right bond). Each
dimension is positive, adjacent bonds agree, and both end bonds are one.
The local bases are orthonormal. Choose an integer center from zero through
the last site. The result is a fresh list of double precision tensors
(real or complex). The input is unchanged. The sweep preserves all amplitudes,
including global phase, within floating point accuracy.

For a site of shape $(l,d,r)$, use reduced Householder QR
(`numpy.linalg.qr`, NumPy 2.6.0, `numpy/linalg/_linalg.py`).

* Sweep left to center, excluding the center. Reshape to $M$ of size
  $ld \times r$. Write $M=QR$, keep $Q$ and multiply $R$ into the next
  site's left bond. The new bond has size $\min(ld,r)$.
* Sweep right to center, excluding the center. Reshape to $M$ of size
  $l \times dr$. Factor $M^\dagger=QR$, keep $Q^\dagger$ and multiply
  $R^\dagger$ into the previous site's right bond. The new bond has size
  $\min(l,dr)$.

Associativity preserves the contracted pair in both directions. The left
sites obey $M^\dagger M=I$ and the right sites obey $MM^\dagger=I$ after
replacement. Contracting the bra and ket from the ends thus gives
$\langle\psi|\psi\rangle=\|A_{\mathrm{center}}\|_F^2$.
For $L$ sites, maximum local dimension $d$ and maximum bond $D$, QR and
one matrix multiply per step cost $O(LdD^3)$ operations. Storage is
$O(LdD^2)$ for the chain and $O(dD^2)$ for a step.

There is no normalization, numerical rank cutoff, energy optimization or
DMRG solver. A rank-deficient bond can retain redundant directions.
Choose input scales for which intermediate products fit double precision.

## Independent checks

The pin command prints one JSON line per case, including site shapes, basis
order, real and imaginary amplitudes, squared norm and source. Before
contracting, `dense` converts each real site to `float64` and each complex
site to `complex128`. On four such sites it evaluates the equivalent of
`np.einsum("aib,bjc,ckd,dle->ijkl", *sites, optimize=False)`.
It sums over every bond for each physical string, with the last site
varying fastest. This direct sum needs exponentially many terms and is
only for small references. The sweep never constructs the dense state.

The oracle uses NumPy 2.6.0 `einsum` and `vdot` in
`numpy/_core/einsumfunc.py` and `numpy/_core/multiarray.py`.
The squared norm is the conjugated dot product of the flattened state
with itself, as in PySCF 2.15.1 `pyscf/fci/addons.py`, `overlap` with
`s=None`. The check requires only NumPy.

* The two branches give $2|1100\rangle+3i|0011\rangle$, with squared norm
  $4+9=13$. A nonunitary gauge and its inverse cancel on the middle bond.
  The test checks every initial amplitude against this analytic state.
* Two copies of a local vector $(x,y)$ have squared norm
  $(|x|^2+|y|^2)^2$. The test uses the stored values of single precision
  real and complex inputs and checks that two `int8` copies of $(2,3)$
  give $169$.
* The complex regression uses seed 93, physical dimensions $(2,3,2,2)$
  and bonds $(1,2,3,2,1)$. It exercises every center, including both ends.

For each center the maximum absolute Gram error must be at most $10^{-12}$.
The maximum absolute amplitude error is bounded by
$10^{-12}\max(1,\|\psi\|_2)$ and each squared norm error by
$10^{-12}\max(1,\langle\psi|\psi\rangle)$, with zero relative tolerance.
Individual QR factors depend on gauge.

The negative controls double one site and halve its neighbor on the same
side of the center. The state and center norm survive, but the corresponding
Gram check must fail. Scaling the center must fail the norm check. Flipping
its sign must fail the amplitude check while both norms and all Grams pass.
