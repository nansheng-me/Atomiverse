# Bipartite entanglement entropy

`bipartite_entropy(C)` returns the von Neumann entropy of either subsystem
of a normalized pure state in nats. This CPU research example takes the
amplitudes of a single bipartition in an orthonormal product basis. Rows
index A, columns index B, and B varies fastest in a flattened state.
For dimensions `m` and `n`, use `C = psi.reshape(m, n, order="C")`.

Run this example from the checkout root with the research interpreter.

```bash
set -euo pipefail
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/cas-entropy "$py" -B - <<'PY'
import numpy as np
from entropy import bipartite_entropy

C = np.array([[1, 1j], [1, -1j]]) / 2
print(bipartite_entropy(C))          # ln(2) nats
print(bipartite_entropy(np.abs(C)))  # zero within roundoff
PY
```

Use a nonempty, finite, two-dimensional array of dtype `float64` or
`complex128`. A different dtype raises `TypeError`. An invalid shape, a
nonfinite entry or a squared norm differing from one by more than
`1e-12` raises `ValueError`. Supply the ordering and any fermionic signs
when constructing the matrix. The routine does no normalization, basis
conversion, orbital partitioning or mixed-state analysis.

## Calculation

Tracing out B gives
$\rho_A[a,c] = \sum_b C[a,b]\,\overline{C[c,b]}$.
For $C = U\,\mathrm{diag}(s)\,V^\dagger$, the eigenvalues of
$\rho_A = C C^\dagger$ are $p_i=s_i^2$ and possible extra zeros.
Transposing $C$ preserves the singular values. We pass the orientation
with at least as many rows as columns to NumPy's `linalg.svd` so that
swapping subsystems keeps the same reduction order for rectangular
matrices. Only the singular values are computed. For a long matrix,
roundoff in the leading singular value can dominate the entropy near a
product state. We use the trace identity
$p_1 = \sum_{a,b}|C[a,b]|^2 - \sum_{i>1}p_i$ for the largest weight.
The first sum uses NumPy's pairwise reduction with a `longdouble`
accumulator, which provides extra precision where available. This uses
the measured norm and keeps even tiny positive weights. Summing
`scipy.special.entr` gives $S=-\sum_i p_i\ln p_i$ with $0\ln 0=0$.
The decomposition takes
$O(mn\min(m,n))$ work and $O(mn)$ storage including the input and workspace.

## Independent checks

Run the offline pins and scoped tests from the checkout root.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/cas-entropy/pin.py
bash qc_research/check.sh cas-entropy
```

The pin script emits one JSON line per state. It forms the joint projector
with `numpy.outer`, traces B with `numpy.trace` over axes 1 and 3 of the
$(m,n,m,n)$ tensor, and checks Hermiticity, unit trace and positivity.
It uses `numpy.linalg.eigvalsh` and `math.fsum` for the entropy. The projector
needs $O(m^2 n^2)$ storage, so use this reference only for small states.

For a large coefficient matrix, contract the partial trace directly.
Use the same interpreter and `PYTHONPATH` as in the first example.

```python
import numpy as np
from pin import reduced_density, reduced_entropy

C = np.repeat([[0.0006], [0.0008]], 1_000_000, axis=1)
print(reduced_entropy(reduced_density(C)))  # zero within 1e-12 nats
```

The rows are proportional, so the exact weights are one and zero. Rounding
in long row inner products can give the zero weight a small positive value
that inflates the entropy. `reduced_density` uses `numpy.einsum` to accumulate
in `longdouble` or `clongdouble` before casting the density back to the input
dtype for diagonalization. The extra precision depends on the platform.
The direct calculation takes $O(m^2 n + m^3)$ work and $O(mn + m^2)$ storage
including the amplitudes. Transpose the amplitudes first if B is smaller.

The direct check uses NumPy 2 or later. It checks the spectrum from
`numpy.linalg.eigh`, then evaluates each eigenvector's Rayleigh quotient
$p_i = (v_i^\dagger \rho_A v_i)/(v_i^\dagger v_i)$ with `numpy.vecdot`.
This equals the eigenvalue for an exact eigenvector. Near the null space,
leakage into occupied directions contributes only quadratically in the
eigenvector error. This limits the spurious entropy that many small
eigenvalue errors can add to a product state. Both spectra must pass the
same positivity check. Every positive refined weight contributes to the
sum. Roundoff can leave a residual of either sign at zero entropy.

A product has one unit weight and zero entropy. A scaled isometry of rank
$r=\min(m,n)$ has $r$ equal weights and entropy $\ln r$. The rectangular
two-by-three example has weights $3/4$ and $1/4$, giving
$-(3/4)\ln(3/4)-(1/4)\ln(1/4)$. All comparisons use absolute tolerance
`1e-12` and zero relative tolerance. Removing the phases in the example
leaves the norm unchanged but makes the rows identical. The regression
checks that this product state fails the original $\ln 2$ comparison.
