# Raman invariants under rotation

Use `raman_invariants(tensors)` to evaluate the nonresonant Placzek invariants
of polarizability derivatives $T=\partial\alpha/\partial Q$ on CPU. Supply one
real symmetric matrix per normal mode. The input shape is `(..., 3, 3)`.
The three float64 outputs preserve the leading axes, so a single matrix
gives three scalars. In order, they are the signed mean $a$, the isotropic
square $a^2$ and the squared anisotropy $\gamma^2$. The mean retains the
derivative units. Both squares have those units squared.

Run this example from the worktree root in Bash with the research interpreter.

```bash
set -euo pipefail
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/spec-raman "$py" -B - <<'PY'
from raman import raman_invariants

a, a2, gamma2 = raman_invariants([[-1, -1, 0], [-1, -1, 0], [0, 0, 2]])
print(a, a2, gamma2)  # 0.0 0.0 12.0
PY
```

The caller chooses the normalization and sign of $Q$. Reversing that sign
reverses $a$ and preserves both squares. The function raises `ValueError`
for dates and durations, including NumPy arrays nested in lists or tuples.
It also rejects complex or nonfinite data and pairwise asymmetry above an
absolute `1e-12` in the input units. Integer pairs must match exactly.
When a floating-point difference rounds to the limit, the function checks
the original pair as exact fractions against the same inclusive limit.
Both entries of each accepted pair contribute as supplied. Use values
whose trace and squares fit float64.
This model assumes the derivatives are already available. It does not
compute normal modes, resonance effects or spectra.
The total activity $45a^2+7\gamma^2$ in an activity table cannot
determine the separate squares.

## Calculation and independent check

For principal values $\lambda_i$, the Placzek convention gives

$$
a=\frac{\mathrm{tr}(T)}{3},\qquad
2\gamma^2=\sum_{i<j}(\lambda_i-\lambda_j)^2
=3\sum_i\lambda_i^2-\left(\sum_i\lambda_i\right)^2
=3\lVert T-aI\rVert_F^2.
$$

The last equality follows by centering the eigenvalues and using orthogonal
invariance of the Frobenius norm. Expanding in Cartesian coordinates gives

$$
\gamma^2 = \sum_{i<j}\left[
\tfrac12(T_{ii}-T_{jj})^2 + \tfrac32(T_{ij}^2+T_{ji}^2)
\right].
$$

Taking differences directly keeps small diagonal gaps independent of any
rounding in the mean. Let $m$ be the largest absolute diagonal gap or
off-diagonal entry. The three gaps and six entries give
$m^2\le 2\gamma^2\le 21m^2$. When the upper bound could overflow float64
or the lower bound allows a subnormal $\gamma^2$ for nonzero $m$, the
function evaluates $(3\lVert T\rVert_F^2-\mathrm{tr}(T)^2)/2$ with exact
fractions of the original entries. Rounding only the final result preserves
finite values under axis permutations and retains the smallest subnormal
for a uniaxial gap of $2^{-537}$. The same exact calculation applies when
$|a|$ reaches the square root of the largest float64 value. It forms the
trace from the original diagonal and rounds $a$ and $a^2$ separately.
This keeps a finite square from overflowing when the trace rounds up.

The function uses Neumaier compensated summation for floating-point
array traces and Python integers for integer array traces and gaps. For
nested lists and tuples, the function keeps integers and converts finite
floats to their exact binary fractions before checking symmetry, summing
the trace and subtracting diagonal entries. This preserves a unit gap
between $2^{53}$ and $2^{53}+1$ even when another entry is `0.0`. If an
array has already rounded those integers to the same float, the original
gap cannot be recovered.

For $N$ modes the calculation takes $O(N)$ work and $O(N)$ temporary
storage with fixed 3D tensors and no diagonalization.

The independent script accepts integer and `fractions.Fraction` principal
values and rounds once per reference value. To avoid fixed-width overflow,
it converts NumPy integers to Python integers before arithmetic, including
the numerator and denominator of each fraction. It forms $R\,\mathrm{diag}(\lambda)R^T$
using SciPy rotation vectors in radians. Each $R e_i$ remains an eigenvector
with eigenvalue $\lambda_i$. The script checks orthogonality and determinant
+1 to `1e-14`, then checks the sorted spectrum with `numpy.linalg.eigvalsh`.
The tests compare all three outputs for five spectra at four orientations,
individually and in a batch. Spectra and invariants use `atol=1e-12` and
`rtol=0` on these model inputs. Separate checks cycle the axes of diagonal
tensors exactly. They require $\gamma^2=1$ for unit gaps above a common
offset of $2^{52}$ and $(a,a^2)=(1/3,1/9)$ for $(2^{53},1,-2^{53})$.
These permutations introduce no floating-point rotation error.

The example is a rotation of $(-2,0,2)$ by $\pi/4$ around $z$. Dropping the
two $xy$ entries leaves the trace unchanged but lowers $\gamma^2$ from 12
to 9. The negative control requires the same comparison to reject this value.

Print one JSON record per spectrum and run only this item's checks from the
worktree root.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/spec-raman/pin.py
bash qc_research/check.sh spec-raman
```
