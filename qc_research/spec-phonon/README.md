# Acoustic sum rule at Γ

`project_asr(phi)` returns the nearest translation-invariant matrix in
Frobenius norm. Supply a finite, real, exactly symmetric Cartesian matrix
of unweighted force constants with shape (3N, 3N), N ≥ 1. Both axes run
in atom order (1x, 1y, 1z, 2x, …). Inputs must fit in float64. The CPU
routine leaves the input intact and returns a new float64 array in the
input units.

Run this example from the worktree root in Bash with NumPy and SciPy
available through the research runner.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/spec-phonon "$py" -B - <<'PY'
import numpy as np
from asr import project_asr

# A two-atom spring with a uniform spurious translation term.
phi = np.kron([[2, -2], [-2, 2]], np.eye(3)) + 0.125
corrected = project_asr(phi)
translations = np.tile(np.eye(3), (2, 1))
print(np.max(np.abs(corrected @ translations)))  # 0.0
PY
"$py" -B qc_research/spec-phonon/pin_asr.py
bash qc_research/check.sh spec-phonon
```

## Projection

The columns of $T = \mathbf{1}_N \otimes I_3$ translate every atom along
one Cartesian axis. The acoustic sum rule requires $K T = 0$. Symmetry
then gives $T^T K = 0$. Since $T^T T = N I_3$, the matrix
$P = I - T T^T / N$ is symmetric and idempotent. On symmetric matrices
the map $\Phi \mapsto P\Phi P$ is self-adjoint in the Frobenius inner
product and idempotent. Its outputs satisfy the rule and it fixes every
matrix satisfying it. This proves the nearest-matrix property.

The CPU implementation views the array as $(i,\alpha,j,\beta)$ and
subtracts the mean over atom $j$, then the updated mean over atom $i$.
The second subtraction restores the grand mean for each Cartesian pair.
A final average with the transpose removes roundoff asymmetry. Each mean
sums $N$ terms, each subtraction can double the peak magnitude, and the
final average adds two entries. When the input peak exceeds the float64
maximum divided by $8N$, the same two reductions use exact fractions of
the float64 inputs. This preserves symmetry without averaging and checks
the range before rounding. Entries at either float64 limit are valid.
Larger magnitudes raise `FloatingPointError`. Both paths use $O(N^2)$
operations and storage, with higher costs per entry for fractions.

## Independent checks

The pin script prints one JSON record with the input, reference, tolerances,
units, versions and maximum error against the exact solution. It uses
`scipy.linalg.helmert` (SciPy 1.18.1, `scipy/linalg/_special_matrices.py`)
to form $B = H_N \otimes I_3$ from the orthonormal contrasts. It restricts
the matrix to relative coordinates and lifts it back as
$B^T (B \Phi B^T) B$. Since $B^T B = P$, this dense $O(N^3)$ calculation
gives the same observable independently of the two mean reductions.

For the three-atom regression, $K_0 = L \otimes S$ uses the path Laplacian
with successive edge weights 1 and 2 and the stiffness tensor
$S = [[3,1,0],[1,4,1],[0,1,5]]$. With $t=T(1,-1,0)^T$ and
$u=e_{1z}-e_{2z}$, the input is

$$
\Phi = K_0 + (tt^T + tu^T + ut^T)/8.
$$

The exact projection is $K_0$ because $Pt=0$ and $L\mathbf{1}=0$.
The mixed terms expose a one-sided correction. The uncorrected input
has zero scalar row sums, yet its largest Cartesian translation residual
exceeds $10^{-3}$. The regression requires the same translation check to
reject this input and accept the projection.

For these small model values, $10^{-12}$ absolute tolerance in model
force-constant units with zero relative tolerance allows float64 roundoff
in the dense products while resolving the defect and checking zeros.
The calculation enforces only uniform translations at Γ. It does not
impose rotational constraints, mass weight the matrix, compute frequencies
or treat finite wave vectors.
