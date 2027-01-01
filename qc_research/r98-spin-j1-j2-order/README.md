# Dimer order on a periodic spin-½ ring

At the Majumdar–Ghosh point a single singlet covering has a staggered bond
mean of magnitude $3/8$. Averaging over the entire ground space restores
translation symmetry. The mean vanishes, but the variance remains finite.

This CPU research example uses $\hbar=J_1=1$, $J_2=1/2$ and site indices
modulo $N$. The analytic function accepts even $N\ge6$. The independent
ground-space and numerical checks cover only $N=6,8$. The result concerns
finite rings at zero temperature and fixed couplings.

## Run from the worktree root

Use the offline environment and the interpreter selected by the research runner.

```bash
slug=r98-spin-j1-j2-order
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
from dimer import dimer_order

for n in (6, 8):
    order = dimer_order(n)
    print(n, order.bond_mean, order.dimer_mean, order.variance)
    print(order.correlation)
PY
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
```

The four fields are exact fractions or, for the correlation, a tuple of
fractions ordered by separation $r=0,\ldots,N-1$.

| Sites | Bond mean | Dimer mean | Variance | Variance with an extra ground projector |
| --- | --- | --- | --- | --- |
| 6 | −7/20 | 0 | 19/120 | 3/20 |
| 8 | −31/84 | 0 | 103/672 | 1/7 |

## Ground-space trace

Write $B_i=\mathbf S_i\cdot\mathbf S_{i+1}$ and
$H=\sum_i(B_i+\mathbf S_i\cdot\mathbf S_{i+2}/2)$. With
$\rho=P_0/\mathrm{Tr}(P_0)$, use $\langle O\rangle=\mathrm{Tr}(\rho O)$ and

$$
D=\frac1N\sum_i(-1)^i B_i,\qquad
C(r)=\left\langle\frac{B_0B_r+B_rB_0}{2}\right\rangle
      -\langle B_0\rangle\langle B_r\rangle .
$$

Translation by one site reverses $D$ and preserves $\rho$. Thus
$\langle D\rangle=0$. Grouping the double sum by separation gives
$V=\langle D^2\rangle-\langle D\rangle^2=\sum_r(-1)^r C(r)/N$.

Expanding the total spin squared of each consecutive triple gives
$H+3N/8=(3/4)\sum_i P_{3/2}(i,i+1,i+2)$. Each triple contains a singlet
in either nearest-neighbor covering $A$ or $B$, so both states minimize
every term. The dense rank check confirms that they span the ground space
on both test rings. Choose phases so the two alternating spin strings
common to the coverings give overlap $s=2^{1-N/2}$. For $X=[A,B]$ and
$t=s^2$, the projector $P_0=X(X^T X)^{-1}X^T$ gives, for real symmetric $O$,

$$
\langle O\rangle=\frac{(O_{AA}+O_{BB})/2-s O_{AB}}{1-t}.
$$

A paired bond has eigenvalue $-3/4$ and an unpaired bond has zero mean
in a covering. Each bond is paired on one side of the cross term, giving
$b=\langle B_i\rangle=(-3/8+3t/4)/(1-t)$. For the symmetrized product in
$C(r)$, let $a_r$ be the average of its two diagonal elements and
$u_r=O_{AB}/s$. Then $C(r)=(a_r-tu_r)/(1-t)-b^2$.

| Separation | $a_r$ | $u_r$ |
| --- | --- | --- |
| Zero | 3/8 | 9/16 |
| Either neighbor, including $N-1$ | 0 | 3/16 |
| Nonzero even | 9/32 | 9/16 |
| Other odd | 0 | 9/16 |

At zero separation use $B_i^2=3/16-B_i/2$. Disjoint bonds commute,
so each paired bond can act on its singlet bra or ket. The diagonal
product survives only when both bonds are paired in the same covering.
For adjacent bonds the spin-½ anticommutator gives
$\mathbf S_i\cdot\mathbf S_{i+2}/4$. In the cross term each endpoint spin
acts as minus the shared spin on its singlet, giving $3s/16$.
Summing the classes yields the independent algebraic check

$$
V=\frac{9/64+3/(32N)-3t/(4N)}{1-t}.
$$

The analytic calculation uses a constant number of distinct contractions
and linear space and arithmetic operations for the full correlation tuple
and its sum. Rational arithmetic costs depend on integer bit length.

## Independent dense check

The executable `pin.py` emits one JSON record per size. The regression
values in `test_dimer.py` came from its offline NumPy 2.6.0 run.
`bond` uses `numpy.kron` to embed
$S_i^z S_j^z+(S_i^+ S_j^-+S_i^- S_j^+)/2$ in the real product basis.
`ground_space` accumulates both periodic ranges and diagonalizes the
full Hamiltonian with `numpy.linalg.eigh`. For $M=2^N$, dense storage is
$O(M^2)$ and diagonalization costs $O(M^3)$.

The columns of $Q$ include every eigenvector within $10^{-10}J_1$ of
the minimum. Require rank two, $E_0=-3N/8$, gap above $10^{-6}J_1$,
$Q^\dagger Q=I$ and $\|HQ-E_0Q\|_F<10^{-11}J_1$. The solver returns
real vectors. `measure` accepts real or complex orthonormal columns.
The symmetrized moment is $\mathrm{Re}\,\mathrm{Tr}[(B_0Q)^\dagger B_rQ]/2$.
Subtract the product of the two ensemble means to obtain $C(r)$.
Compute $\mu=\mathrm{Tr}(Q^\dagger DQ)/2$ and $V=\|DQ\|_F^2/2-\mu^2$ directly.

The tests check every separation, the alternating sum, the direct variance
and invariance under both a real rotation of $Q$ and multiplication of
its second column by $i$. Numerical comparisons use
absolute tolerance $10^{-12}$ and zero relative tolerance unless specified
above. Inserting $P_0$ between the two factors of $D$ discards excited-state
components. The resulting $\|Q^\dagger DQ\|_F^2/2-\mu^2$ must undershoot $V$ by
more than $10^{-3}$ on each ring. A separate check constructs a single
covering and verifies its signed mean of $-3/8$.
