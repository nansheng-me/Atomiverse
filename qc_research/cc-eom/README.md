# IP-EOM left and right normalization

This CPU example checks the scale and pairing of eigenvectors for a supplied
ionization-potential equation-of-motion (IP-EOM) Jacobian. It uses one
one-hole (1h) coordinate followed by one two-hole/one-particle (2h1p)
coordinate. The real, nonsymmetric model in Hartree is

```text
        [ 2  1 ]
J = ¼ × [ 2  3 ] .
```

## Run from the worktree root

The scoped environment supplies Python 3.12, NumPy and SciPy.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/cc-eom/pin.py
PYTHONPATH=qc_research/cc-eom "$py" -B - <<'PY'
import numpy as np
from ip_eom import solve

energies, left, right = solve(np.array([[2, 1], [2, 3]]) / 4)
print(energies)       # [0.25 1.  ] Ha
print(left.T @ right)  # identity to roundoff
PY
bash qc_research/check.sh cc-eom
```

## Convention and algorithm

`solve(J)` returns the ascending energies in Ha and two matrices with one
left and one right column per root. For each root ωᵢ the equations are
Jrᵢ = ωᵢrᵢ and Jᵀlᵢ = ωᵢlᵢ. SciPy 1.18.1
(`scipy/linalg/_decomp.py`, `eig`) computes both sides in one float64
LAPACK GEEV solve. A single permutation sorts both sets of columns.
After unit normalization of both sides, divide each left column by its
**signed** overlap with its right partner. This leaves ‖rᵢ‖₂ = 1 and
lᵢᵀrᵢ = 1 regardless of the signs chosen by the solver. For distinct roots,
(ωᵢ − ωⱼ)lᵢᵀrⱼ = 0, so the full overlap LᵀR is the identity.
For n coordinates the dense solve costs O(n³) time and O(n²) storage.
Column scaling costs O(n²).

The convention comes from PySCF 2.15.1, `pyscf/cc/eom_rccsd.py`.
`amplitudes_to_vector_ip` packs 1h before flattened 2h1p amplitudes.
`perturbed_ccsd_kernel` solves each side separately and
`_sort_left_right_eigensystem` pairs compatible roots by overlap.
`ipccsd_star_contract` divides both left blocks by
l₁ᵀr₁ + vec(l₂)ᵀvec(r₂) before the triples permutation. The dense model
already has paired columns and uses the same signed dot product.

## Exact check and limits

The standalone pin uses only integer and rational arithmetic. The trace
and determinant of 4J are 5 and 4. The positive square discriminant 9
gives roots (5 ± 3)/8 Ha for J. For each root i with other root j,
Pᵢ = (J − ωⱼI)/(ωᵢ − ωⱼ) preserves rᵢ and annihilates rⱼ.
Thus Pᵢ = rᵢlᵢᵀ, independent of eigenvector signs. The pin verifies
Pᵢ² = Pᵢ and P₁ + P₂ = I exactly and prints one JSON record of fractions.

For this well-separated, order-one model, absolute tolerances allow
float64 roundoff. Both energies and each left and right residual 2-norm
must agree with the reference energies and zero, respectively, within
1e-12 Ha. Unit right norms, all overlap entries and both projectors
use 1e-12 dimensionless. Relative tolerance is zero. Doubling the first
left column preserves both eigen-equations but changes only the first
overlap diagonal from 1 to 2. The negative control requires the same
identity check to reject that change.

The solver accepts a nonempty finite real square matrix. For object arrays,
it checks each entry and raises `ValueError` for complex scalars before
conversion to float64. It also rejects complex or repeated computed roots
and absolute pair cosines below 1e-7.
Nearly degenerate roots can still lose accuracy. This model does not
build a molecular CCSD Jacobian, compute triples corrections, resolve
degenerate subspaces or exercise a GPU.
