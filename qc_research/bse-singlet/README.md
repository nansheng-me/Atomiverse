# Singlet spin factors in static TDA-BSE

Run the CPU checks from the worktree root.

```bash
bash qc_research/check.sh bse-singlet
```

The two tests read [the fixed spin matrices](reference.jsonl) without importing
PySCF. They exercise [the spatial solver](../fixtures/bse/bse.py) directly.
Here is the one-transition example, also from the worktree root.

```bash
source <(grep '^py=' qc_research/check.sh)
"$py" -B - <<'PY'
import numpy as np
from qc_research.fixtures.bse.bse import solve

factor = np.array([[0.2, 0.1], [0.1, 0.3]])
result = solve([-0.3, 0.2], np.multiply.outer(factor, factor), 1)
print(result["singlet"])  # [0.46444444] Ha
PY
```

The model has a closed shell and real orthonormal orbitals at Γ. Occupied
bands come first. The same orbital energies in Hartree enter static screening
and the diagonal, with no quasiparticle override. The Tamm–Dancoff approximation
(TDA) drops de-excitations. These finite models test spin coefficients on CPU.
They do not determine optical brightness or cover multiple k points, dynamical
screening, spin flips or accelerator execution.

## Independent spin reference

[The pin generator](pin.py) passes identical α and β energies and factors to
PySCF 2.15.1, `pyscf/gw/bse.py`, `bse_full_diagonalization("u", ..., TDA=True)`
(lines 49–169). Its screening uses `_get_lpq_bar` (lines 1481–1517).
See Hillenbrand, Li and Zhu, *J. Chem. Phys.* **162**, 174117 (2025).
The generator uses no spatial solver outputs.

For transition $p=(i,a)$, the virtual index varies fastest and
$G_{pp}=\epsilon_a-\epsilon_i>0$. The symmetric factors define the
chemist's integrals exactly, $V_{rs,tu}=\sum_P L_{Prs}L_{Ptu}$.
With $F_{Pp}=L_{Pia}$, the two time orderings give a response
$-2FG^{-1}F^T$ per spin. The two spin copies therefore give

$$
\bar L=(I+4FG^{-1}F^T)^{-1}L,\qquad
D_{ia,jb}=\sum_P L_{Pij}\bar L_{Pab},\qquad X_{ia,jb}=V_{ia,jb}.
$$

PySCF calls the bare contribution Coulomb. In electron–hole language this
is exchange. Its unrestricted TDA coefficient is $(4/2)/2=1$ in every
spin block. Only equal-spin blocks contain the gap and screened attraction.
For the ordered α→α and β→β transitions,

$$
H=\begin{pmatrix}G-D+X&X\\ X&G-D+X\end{pmatrix},\quad
U=\frac{1}{\sqrt{2}}\binom{I}{I},\quad U^THU=G-D+2X.
$$

The two diagonal blocks contribute $2/2$ of the gap and direct term,
and the four blocks contribute $4/2$ of the exchange. The generator
concatenates both spin parts of every eigenvector as a row of $R$, checks
orthonormality, and reconstructs $H=R^T\operatorname{diag}(E)R$.
This retains entire degenerate subspaces without assigning spins by root
order. It checks symmetry and equality of the corresponding spin blocks,
then diagonalizes half the sum of all four blocks. Each JSON line stores
the PySCF version, inputs, transition order, full spin matrix, projected
spectrum and energy tolerance. Nonfinite values are rejected.

## What the checks distinguish

[The tests](test_singlet.py) form the integrals in one Gram product.
The fixture uses the Woodbury identity with metric $G/4+F^TF$.
The tests compare the following signed differences before checking the
whole singlet matrix and its spectrum.

| Spatial result | Unrestricted reference |
| --- | --- |
| $H_t-G$ | $H_{\alpha\alpha}-H_{\alpha\beta}-G=-D$, also checked with β first |
| $H_s-H_t$ | $H_{\alpha\beta}+H_{\beta\alpha}=2X$ |
| $H_s$ | $U^THU$ |

For all spatial singlet columns $C$, the tests verify
$HUC=UC\operatorname{diag}(E_s)$ and orthonormality of $UC$.
The scalar energy is $0.5-0.06/1.08+0.02$ Ha. The five-orbital case has
two occupied bands and six transitions. Both signed contributions couple
different transitions and are linearly independent.

Absolute tolerances for entries, energies and residuals are 1e-13 Ha
for the scalar and 1e-12 Ha for the coupled case. Orthonormality uses
1e-12 dimensionless. Relative tolerance is zero and NaNs fail. In each
case, halving exchange and doubling the direct attraction separately
must fail the same matrix comparison by more than 100 times the tolerance.

For $n$ orbitals, $r$ factors and $m$ transitions, the auxiliary
screening and spin matrix assembly cost
$O(r^3+r^2 n^2+r m^2)$. Dense diagonalization and reconstruction cost
$O((2m)^3)$. The spatial Gram product costs $O(r n^4)$, and the fixture
uses $O(m^3+m^2 n^2+m n^4)$ work and $O(n^4)$ storage for dense screening
and diagonalization. Only pin generation needs the unrestricted solve.

## Regenerate offline

With PySCF 2.15.1 in the runner's environment, run the following from
the worktree root. Standard output contains the scalar and coupled records
in that order. To update the pin, redirect the final command to
`qc_research/bse-singlet/reference.jsonl` and rerun the scoped check.
Different eigensolver builds can change the last digits.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/bse-singlet/pin.py
```
