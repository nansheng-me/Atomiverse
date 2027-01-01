# RI-MP2 auxiliary metric truncation

This CPU research example fits real molecular pair integrals before an
RI-MP2 contraction. It takes precomputed integrals in memory. It does
not generate orbitals, evaluate an MP2 energy or change the engine.

## Run from the worktree root

```bash
set -euo pipefail
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/mp2-ri-metric "$py" -B - <<'PY'
from metric import fitted_pairs

b = fitted_pairs([[4, 0], [0, 1e-9]], [[2, 4], [1, 1]], 1e-7)
print(b.shape[0])  # 1 retained mode
print(b.T @ b)     # [[1, 2], [2, 4]] in Ha
PY
bash qc_research/check.sh mp2-ri-metric
```

## Inputs and result

`fitted_pairs(metric, pairs, cutoff)` accepts finite real arrays. The
auxiliary Coulomb metric \(J_{PQ}=(P|Q)\) must be symmetric and positive
semidefinite with shape \((m,m)\). The matrix \(T_{Pk}=(P|\mu\nu)\)
has shape \((m,p)\). Pair columns retain their order. Use a finite
nonnegative absolute cutoff \(\tau\) in the same units as \(J\).
With normalized Gaussian functions in atomic units, \(J\) has units
of Ha bohr³, \(T\) of Ha bohr³ᐟ² and the fitted pair matrix of Ha.

For \(J=U\Lambda U^T\), keep only \(R=\{i:\lambda_i>\tau\}\).
The returned float64 factor and its observable satisfy

\[
 B=\Lambda_R^{-1/2}U_R^T T,\qquad
 G=B^T B=T^T U_R\Lambda_R^{-1}U_R^T T=T^T J^+_\tau T .
\]

Read the retained rank \(r\) from `b.shape[0]`. An empty retained space
gives shape \((0,p)\) and zero fitted interactions. Eigenvector signs and
rotations in degenerate subspaces cancel in \(G\). Compare rank and
\(G\) across implementations.

NumPy's symmetric eigensolver factors the metric once. The spectral
radius is at most \(m\max_{PQ}|J_{PQ}|\). Let \(s\) be the smallest
power of two greater than \(m\). If \(\max_{PQ}|J_{PQ}|\) reaches the
float64 maximum divided by \(s\), diagonalize \(J/s\) and compare its eigenvalues
\(\mu_i\) with \(\tau/s\). Form the denominator as
\(\sqrt{\mu_i}\sqrt{s}\) so that even when \(s\mu_i\) overflows, the
factor can stay finite. For example, with every entry of a two-by-two
metric equal to \(a=10^{308}\), cutoff \(a\) and pair column
\((\sqrt a,\sqrt a)^T\), the retained rank and Gram value are both 1.

Scaling retained eigenvectors before the matrix product shares the work
across all pairs.
Cost is \(O(m^3+rmp)\) with \(O(m^2+mp+rp)\) storage including inputs and
output. Only the checks form a Gram matrix or a dense pseudoinverse.

The input must have matching triangles. Negative eigenvalues beyond
\(m\epsilon_{64}|\lambda_{\max}|\) raise `ValueError`. The cutoff acts on
the computed spectrum, so modes within roundoff of the threshold can
change rank between solvers. Explicit pseudoinverses can lose accuracy
when the retained spectrum itself is poorly conditioned.

## Reproduce the independent reference

Run the offline generator with the scoped interpreter and compare its
single JSON record with [reference.json](reference.json).

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/mp2-ri-metric/pin.py
```

[pin.py](pin.py) uses H₂ at 1.4 bohr in STO-3G with two unit-coefficient
auxiliary s shells per atom, exponents 1 and \(1+2^{-14}\) bohr⁻².
PySCF 2.15.1 builds the auxiliary basis with `df/addons.py::make_auxmol`.
In `df/incore.py`, `fill_2c2e` and `aux_e2` give the metric and packed
lower-triangle columns (00, 10, 11). Calling `cholesky_eri` with
`decompose_j2c="eig"` forces `_eig_decompose` with `lindep=1e-7`.
Two positive modes lie below the cutoff and two above. The generator
requires agreement with the SVD in SciPy's `linalg/_basic.py::pinv`
using `atol=1e-7, rtol=0`. Both the generator and regression require
exact rank and absolute Gram error at most \(10^{-11}\) Ha with zero
relative tolerance.

For the analytic control, a unit-diagonal metric with off-diagonal
\(1-\delta\) and \(\delta=2^{-30}\) has sum and difference eigenvalues
\(2-\delta\) and \(\delta\). The pair column
\((1+\sqrt\delta,1-\sqrt\delta)^T\) gives the retained scalar
\(2/(2-\delta)\) within \(10^{-12}\) in model units. An untruncated solve
adds 2. The test requires that solve to miss by more than 1 and fail
the same numerical check.
