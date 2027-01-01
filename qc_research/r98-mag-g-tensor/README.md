# Recover the Zeeman metric from doublet splittings

This CPU research example fits the dimensionless field-frame metric
`G = g.T @ g` of a synthetic spin-½ doublet. It assumes an isolated pair of
levels with a linear Zeeman response. It does not predict a molecular g tensor.

## Run from the checkout root

```bash
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -B qc_research/r98-mag-g-tensor/pin.py
bash qc_research/check.sh r98-mag-g-tensor
PYTHONPATH=qc_research/r98-mag-g-tensor "$py" -B - <<'PY'
import numpy as np
from g_tensor import fit_g_tensor
from pin import DIRECTIONS

q = np.array([106, 88, 58, 45, 149, 90, 74, 29, 117]) / 18
fit = fit_g_tensor(DIRECTIONS, np.sqrt(q), b=1.0)
print(fit.metric, fit.magnitudes, fit.sign_ambiguity)
n = np.array([1, 2, 3]) / np.sqrt(14)
print(np.sqrt(n @ fit.metric @ n))  # 1.0764432909959347 to roundoff
PY
```

Pass finite real nonzero direction rows of shape `(m, 3)`, one finite
nonnegative splitting per row and a common positive scalar
\(b=\mu_B |B|\) in the same energy units as the splittings. Row lengths
are ignored. Use float64-representable data, squared ratios and metric
spectrum. A positive gap whose ratio or squared ratio rounds to zero
raises `ValueError`. Exact zero gaps and nonzero subnormal squared ratios
are valid. Invalid data, insufficient coverage and materially negative
eigenvalues also raise `ValueError`.

## What the fit measures

For a unit field direction \(n\), let \(v=g n\). The Hamiltonian is

\[
H=\frac b2
\begin{pmatrix}v_z & v_x-i v_y\\ v_x+i v_y & -v_z\end{pmatrix}.
\]

The Pauli anticommutator gives \(H^2=b^2\|v\|^2 I/4\). Since the trace
vanishes, the upper minus lower energy is \(\Delta=b\|v\|\), so
\(q=(\Delta/b)^2=n^T G n\). In the specified field frame even the
off-diagonal signs of G are observable. Every orthogonal left factor
\(Q\) gives the same gaps for \(Qg\). Splittings cannot fix signed
principal g values, the determinant sign of nonsingular g or the sense
of a principal axis. Repeated eigenvalues determine a subspace.

For each normalized row \((x,y,z)\), the design row is
\((x^2,y^2,z^2,2xy,2xz,2yz)\). NumPy's `lstsq` solves the rectangular
system directly with `rcond=1e-12`. The fit requires rank six and
\(\epsilon_{64}\,s_{\max}/s_{\min}<10^{-12}\), where \(\epsilon_{64}=2^{-52}\)
and the \(s_i\) are the design singular values. This screens for roundoff
amplified to the tighter eigenvalue threshold. Nearly repeated directions
can otherwise split an isotropic spectrum when rows are reordered.

The condition number alone cannot bound the absolute error in a metric
entry. For example, when the only row probing \(G_{yz}\) is nearly parallel
to y, reordering exact isotropic samples can shift the fitted \(G_{yz}\)
by more than 1e−12 before refinement.

For every accepted design A, the fit refines the coefficient vector c
once. It recomputes \(r=q-Ac\) from the supplied directions
and gaps in NumPy `longdouble`, solves \(A\delta \simeq r\) by the same
float64 least squares method and uses \(c+\delta\). This corrects the
part of the residual in the column space of A. The extra precision depends
on the platform and cannot restore precision lost in the input gaps.
The conditioning screen estimates roundoff. It cannot bound measurement error.

Inspect `rank` and `singular_values` for coverage. The nine example directions
give condition number √2. Reversing a direction adds no independent row.
The vector `residual` gives predicted minus observed q, even for a square
system. Small residuals alone cannot rule out poor conditioning, nonlinear
field response or additional levels. The example has no stochastic sampling.

The symmetric `metric` retains the raw fit. With
\(L=\max(1,\max_i |\lambda_i|)\), eigenvalues below \(-10^{-12}L\)
are rejected. The ascending `magnitudes` are square roots with
\(|\lambda_i|\le 10^{-12}L\) reported as unresolved zero. The ordered
`projectors` are \(V V^T\) for groups within \(10^{-10}L\) of each
group's smallest eigenvalue. The trace gives the multiplicity.
The fit uses two m-by-6 least squares solves for O(m × 6²)
work and O(m × 6) storage. A single 3-by-3 `eigh` supplies all principal
subspaces.

## Independent checks

[pin.py](pin.py) emits one JSON record. It diagonalizes batches of complex
2-by-2 Hermitian matrices with `eigvalsh`, independently of the fit.
Before taking norms, `dense_gaps` converts directions to float64 and divides
each row by its largest absolute component. The scaled norm lies between
1 and √3, so even very long or short nonzero rows give the same splitting
as their unit vectors.
The spin convention follows PySCF 2.15.1 `pyscf/lib/numpy_helper.py`
(`PauliMatrices`) and `pyscf/scf/ghf.py` (`GHF.get_hcore`, σ/2).
Only NumPy is needed for the model and fit. The NumPy 2.6.0 routines
are in `numpy/linalg/_linalg.py` at lines 1246, 1489 and 2412.

Use \(g=\mathrm{diag}(1,2,3)R\) with rows of R given by
(1,2,2), (2,1,−2), (−2,2,−1), each divided by three.
The example q values follow x, y, z, xy±, xz±, yz± order. Axis values
give the diagonal and half the difference of each normalized plus/minus
pair gives the corresponding off-diagonal. This polarization check yields

\[
G=\frac19\begin{pmatrix}53&-26&4\\-26&44&-22\\4&-22&29\end{pmatrix}.
\]

The held-out direction has q = 73/63. The tests also use principal
magnitudes (2, 2, 3), (2, 2 + 1e−12, 3), (2, 2, 2) and (0, 2, 3).
Rows of R supply the independent subspaces. Absolute tolerances are
1e−12 for the metric, squared gaps, held-out splitting and magnitudes,
and 1e−10 for projectors, with zero relative tolerance. Substituting
`g @ g.T` must fail the metric assertion.
