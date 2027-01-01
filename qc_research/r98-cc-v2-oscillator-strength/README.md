# Two-sided oscillator strengths in a three-state model

This CPU example checks the length-gauge transition formula for a finite
Hamiltonian under a nonunitary change of basis. It assumes well-conditioned,
distinct real roots. It does not solve molecular coupled-cluster amplitude
equations or resolve degenerate subspaces.

## Run from the worktree root

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-cc-v2-oscillator-strength
d=qc_research/$slug
"$py" -B "$d/pin.py"
bash qc_research/check.sh "$slug"
PYTHONPATH="$d" "$py" -B - <<'PY'
import numpy as np
from biorthogonal import solve, transform, transitions
from pin import model

s = np.array([[1, 1/2, 1j/4], [0, 1, -3/8], [0, 0, 1]])
a, dipoles = transform(*model(), s)
gaps, weights, strengths = transitions(*solve(a), dipoles)
print(gaps, weights, strengths)
PY
```

The first command using Python emits a single JSON record with the original
inputs, NumPy version, units and reference values. The final command prints
the CPU results in increasing excitation energy.

## Independent spectrum

Using zero-based indices, set $H_{01}=-1$ and $H_{22}=2$ in Hartree.
In $e a_0$, set $D_x=\mathrm{diag}(1/2,-1/2,0)$, $(D_y)_{02}=1/2$,
$(D_z)_{01}=i/4$ and $(D_z)_{12}=1/4$. Complete each matrix by Hermitian
symmetry and set all remaining entries to zero.

The normalized sum and difference of states 0 and 1 have energies $-1$ and
$1$ Ha. State 2 has energy $2$ Ha. Acting on the ground state, the dipoles
give excited-state amplitudes $(1/2,0,i/4)$ and
$(0,1/(2\sqrt{2}),1/(4\sqrt{2}))$. Squaring their moduli gives the table.
The pin independently diagonalizes $H$ with NumPy 2.6.0
(`numpy/linalg/_linalg.py`, `eigh`) and projects $D_a u_0$ onto all excited
eigenvectors. It has no dependence on the change of basis or the CPU solver.

| Root | Gap (Ha) | $W_x$ | $W_y$ | $W_z$ | Sum | $f$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 1/4 | 0 | 1/16 | 5/16 | 5/12 |
| 2 | 3 | 0 | 1/8 | 1/32 | 5/32 | 5/16 |

Weights and sums are in $(e a_0)^2$. Strengths are dimensionless.

## Biorthogonal calculation

The upper triangular $S$ in the example produces $A=S^{-1}HS$ and
$B_a=S^{-1}D_aS$. The CPU code stacks $HS$ and all $D_aS$ as columns of
one right-hand side for NumPy `solve`. SciPy 1.18.1
(`scipy/linalg/_decomp.py`, `eig`) returns paired left and right columns.
Apply one energy ordering, take the adjoint of the left columns once and
divide each bra by its overlap with the corresponding ket. Check both
eigen-equations and $LR=I$.

For each simple root, $R_n=S^{-1}u_n c_n$ and $L_n=u_n^\dagger S/c_n$.
The two matrix elements carry reciprocal factors $c_n/c_0$ and $c_0/c_n$.
Their direct product cancels those factors. Conjugating either element
again would spoil this cancellation.

$$
W_{na}=(L_0 B_a R_n)(L_n B_a R_0)=|u_n^\dagger D_a u_0|^2,
\qquad f_n=\frac{2}{3}(E_n-E_0)\sum_a W_{na}.
$$

This follows the two-direction convention of PySCF 2.15.1
(`pyscf/cc/eom_rccsd.py`, `eeccsd_left_eigenvectors`, `eeccsd_trans_rdm1`,
`eeccsd_transition_dipole` and `eeccsd_oscillator_strength`). The finite
model uses the ordinary vector overlap and explicit dipole matrices.

For $N$ states and three Cartesian components, dense transformations,
diagonalization and eigenvector checks cost $O(N^3)$ with $O(N^2)$ storage.
The `transitions` function takes a one-dimensional vector of ascending
energies, normalized bras as rows, kets as columns and a contiguous complex
dipole stack of shape $(3,N,N)$. It raises `ValueError` for a column of
energies or if the energy count differs from the bra row or ket column count.
Projecting only from and to the ground state costs $O(N^2)$ and uses
$O(N)$ extra storage.

The tests use zero relative tolerance and absolute tolerance $10^{-12}$
in the indicated units, including imaginary leakage and dimensionless
overlap errors. They repeat the contraction after multiplying the kets by
$(2i,-1/2,1+i)$ and dividing the bras by the same factors without further
normalization. The one-sided square $|L_0 B_a R_n|^2$ must then miss at least
one exact weight by more than $10^{-3}\,(e a_0)^2$.
