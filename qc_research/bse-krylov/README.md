# Clustered singlet eigenpairs at Γ

This CPU regression checks the lowest **complete three-dimensional eigenspace**
of a real, closed-shell, static Tamm–Dancoff BSE model. The fourth root guards
the upper boundary. A change of basis inside an exact degeneracy must leave the
answer unchanged. In a split cluster, each column must also solve the equation
for its assigned energy.

## Run offline

From the worktree root, use the existing research Python environment with
NumPy, SciPy and PySCF. The pin prints one JSON line per model. Each line
includes the orbital energies, density factor, library versions, tolerances,
three energies, guard energy and rank-three projector. The tests recompute
the reference in memory and need no saved output.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/bse-krylov/pin.py
bash qc_research/check.sh bse-krylov
```

Expect four passing tests with no skips. The models have one occupied orbital
at −0.3 Ha and N empty orbitals at −0.3 Ha plus the gaps D. The first four
gaps are 0.5 + jδ Ha for j = 0, 1, 2, 3, and the remaining gaps are equally
spaced from 0.8 to 1.8 Ha. The exact case uses N = 8 and δ = 0. The split
case uses N = 24 and δ = 10⁻⁷ Ha.

## Independent reference

One symmetric density factor F in √Ha has occupied block 0.2, empty block
0.3 I and transition column g with entries 0.05 for the first four and 0.01
elsewhere. For the chemist's integrals and static singlet Hamiltonian,

$$
V_{pq,rs}=F_{pq}F_{rs},\qquad
s=1+4\sum_a g_a^2/D_a,\qquad W=V/s,\qquad
H=\operatorname{diag}(D)-(0.06/s)I+2gg^T.
$$

Spin and the two transition orientations give the factor four in screening.
The direct attraction is diagonal and the bare singlet exchange is positive
and rank one. For δ = 0, vectors supported on the first four coordinates
with zero sum have energy 0.5 − 0.06/s Ha. Exchange lifts the remaining
direction, so the exact projector is
$(I_4-\mathbf{1}\mathbf{1}^T/4)\oplus 0$.

[The pin](pin.py) compares this H with [the dense fixture](../fixtures/bse/bse.py)
using `solve`, which screens all orbital pairs by a transition-space Cholesky
solve and diagonalizes both spin matrices. PySCF 2.15.1
(`pyscf/gw/bse.py`, `_get_lpq_bar` and `bse_full_diagonalization` with
`"s"` and `TDA=True`) independently screens in auxiliary space and calls
SciPy's Hermitian eigensolver. Its occupied and virtual indices are flattened
into one column per root. Both dense references must agree on the four
energies and the lowest projector. The exact case also checks the analytic
triple and projector.

## Krylov check

[The tests](test_krylov.py) call [the iterative fixture](../fixtures/bse/iterative.py).
`screen` solves the ordered-pair Dyson equation with polarization −2/D in
each orientation. `operator` reuses W for blocked direct and exchange
contractions. `lowest` uses SciPy `eigsh` with seed 92, smallest algebraic
roots and solver tolerance 10⁻¹². Nonconvergence propagates. The checker
takes four finite sorted energies, an N × 4 real matrix C and four residual
norms from the operator. It also recomputes each residual against the
analytic H. All bounds are absolute.

| Quantity | Bound |
| --- | --- |
| Dense H per entry and reference energies per root | ≤ 10⁻¹² Ha |
| Reference projector Frobenius error | ≤ 10⁻¹⁰ |
| Dense third minus first and fourth minus third | ≤ 4 × 10⁻⁷ Ha and ≥ 10⁻² Ha |
| Ritz energy error and each Euclidean residual, both actions | ≤ 10⁻¹⁰ Ha |
| Frobenius error of the four-column Gram matrix from identity | ≤ 10⁻¹⁰ |
| Frobenius error of the lowest three-column projector | ≤ 10⁻⁹ |

For orthogonal R, $(C_3R)(C_3R)^T=C_3C_3^T$. The exact rotation test
exercises this freedom. Mixing one exact column with the guard by
$\theta=2\times10^{-9}$ radians keeps residuals small but moves the
projector by $\sqrt{2}|\sin\theta|$. Swapping the outer split columns
while retaining the ordered energies preserves the projector but violates
the eigenpair equations. Each negative control requires its specific failure.

For one occupied orbital, the ordered-pair solve costs O(N⁶) work and O(N⁴)
storage. The dense fixture's screening update costs O(N⁵) work. Dense
diagonalization costs O(N³), while each iterative action and the explicit
fixed-rank projector comparison cost O(N²). Only the excitation action is
implicit. These small interacting models exclude complex orbitals,
finite momentum, dynamical screening and device execution.
