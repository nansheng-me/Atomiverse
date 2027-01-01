# Biorthogonal closure for a coupled-cluster response model

Run from the research checkout root with the local scientific Python environment.
The first command sequence prints one JSON object. Complex numbers and arrays
have separate `real` and `imag` parts. The scoped test starts the pin in a fresh
process and compares the CPU solution with it.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-cc-biorthogonal/pin.py
bash qc_research/check.sh r98-cc-biorthogonal
```

This dimensionless 3 × 3 model isolates the linear algebra of a non-Hermitian
Jacobian. It uses a Euclidean complex inner product. Molecular amplitudes,
spin-adapted metrics, Davidson convergence and device execution are outside
this check.

## Independent pin

In [pin.py](pin.py), take $u=(1,i,1)^T$, $v=(1,i/2,-1/2)^T$ and
$N=uv^T$ with an ordinary transpose. Since $v^Tu=0$, $N^2=0$ and
$S=I+N$ has inverse $T=I-N$. Set
$A=S\operatorname{diag}(1,1+\delta,3)T$ for $\delta=2^{-26}$ and $0$.
The columns of $S$ and rows of $T$ are exact right vectors and left covectors.
For the pair and the singleton, respectively, use $C=\{1,2\},\{3\}$.

$$
P_C=S_{:,C}T_{C,:},\qquad
G(z)=S\operatorname{diag}((z-\lambda_j)^{-1})T,\qquad z=2+0.5i.
$$

From $TS=I$, $P_CP_D=\delta_{CD}P_C$ and $\sum_C P_C=I$.
The left projectors are $P_C^\dagger$. A separate dense solve of
$(zI-A)G=I$ checks the closed form. The pin never calls an eigensolver.

For a more oblique similarity, replace $N$ by $8N$. The same closed forms
hold because $(8N)^2=0$. The scaled split case checks both projectors,
closure, cross-block duality and both responses directly against these
formulas. A double-precision dense solve can lose more than $10^{-12}$
on this input. For the scaled exact doublet, swap the first two coordinates
of the operator and its references to check that roundoff in the invariant
subspace does not mimic a defect.

For the Jordan control with diagonal $(1,1,3)$ and sole off-diagonal entry
$J_{12}=1$, $(J-I)x=(x_2,0,2x_3)^T$. The double root has only one
independent eigenvector and must be rejected. The other controls preserve
this nullity. One replaces the leading block of $J-I$ by
$\tfrac12\begin{pmatrix}1&1\\-1&-1\end{pmatrix}$, an orthogonal rotation
of the same nilpotent block. Another scales $J_{12}$ to $10^{-7}$. The
third multiplies the rotated nilpotent block by 128, so numerical splitting
can exceed the projector grouping cutoff.

The fourth control couples the pair to the third mode. With
$Q=[(e_1-e_3)/\sqrt{2},e_2,(e_1+e_3)/\sqrt{2}]$ and $b=128\sqrt{2}$,

$$
A=\begin{pmatrix}2&128&1\\128&1&128\\1&-128&2\end{pmatrix},\qquad
Q^\dagger A Q=\begin{pmatrix}1&b&0\\0&1&b\\0&0&3\end{pmatrix}.
$$

At the double root 1, the last row of the shifted system forces the third
coordinate to zero, and the first row forces the second to zero.

The last two controls set $J_{12}=10^{-7}$ and $J_{13}=32768$. In both,
the last row forces $x_3=0$ and the first forces $x_2=0$. With $J_{23}=0$,
the left projection reduces the apparent coupling by a factor of
$\sqrt{1+(32768/2)^2}$, giving numerical rank zero. With $J_{23}=8$, the
projection has numerical rank one but fits a scalar offset within the
rank tolerance. Restoring the principal axes reveals the $10^{-7}$
coupling in both cases. Every defect must raise the rank error before
the first linear solve.

For a resolved split with the same apparent rank loss, use diagonal
$(1,1+2^{-26},3)$ and sole off-diagonal entry $A_{13}=6144$.
The singleton projector is $(3072,0,1)^T e_3^T$ and the doublet projector
is its complement. The only off-diagonal entry of the resolvent is
$G_{13}=6144/((z-1)(z-3))$. Projection shrinks one singular value of
the shifted doublet by $1/\sqrt{1+3072^2}$. Both singular values recover
to $2^{-27}$ after restoring the principal axes.

For a semisimple control, take $M=(4,4,2)^T(5,-5,1)$ and $A=I+M$.
Since $M^2=2M$ and $M$ has rank one, the singleton projector at 3 is
$P_3=M/2$ and the doublet projector at 1 is $P_1=I-P_3$. The exact
response is $P_1/(z-1)+P_3/(z-3)$.

## CPU calculation and checks

In [test_biorthogonal.py](test_biorthogonal.py), `decompose(a)` obtains paired
unit columns from one complex GEEV call. It groups roots by connected
components of the graph with edges $|\lambda_i-\lambda_j|\le 10^{-6}$
and applies the same permutation to both eigenbases. Moving the third
root to $1+\delta/2+i$ by adding $(1+\delta/2+i-3)P_{\{3\}}$ to $A$
preserves both projectors. The close pair must still form one block even
though the distant root sorts between its members.

Each full eigenbasis and each block overlap
must have $\sigma_{\min}>10^{-10}\max(1,\sigma_{\max})$ before use.
This absolute floor also rejects a uniformly tiny overlap.

Roundoff can split a Jordan doublet enough to pass both basis checks.
For $s=\lVert A\rVert_\infty$ and $\eta=n\epsilon$ with machine precision
$\epsilon$, consider a Jordan doublet with off-diagonal entry $s$. A
perturbation $\eta s$ in the opposite corner moves its roots by
$\pm\sqrt{\eta}s$. Coupling to a third mode can amplify this split.
Use the existing singular values to compute
$\kappa=\max(\kappa_2(L),\kappa_2(R))$ for the two computed bases.
The Bauer–Fike theorem applied to a diagonalizable approximation gives
a root displacement scale $\kappa\eta s$ for a perturbation of 2-norm
$\eta s$. This is a screening estimate because the actual backward error
is unknown. Check pairs whose disks overlap, using radius
$\max(\sqrt{\eta}s,\kappa\eta s)$. This broadens the search only.
The pair rank test below decides rejection, and the projector
grouping still uses $10^{-6}$.

Use thin QR factorizations of the pair's left and right columns to obtain
$Q_L,Q_R$. With midpoint $\mu$, form $D=Q_L^\dagger(A-\mu I)Q_R$ and
$W=Q_L^\dagger Q_R$. If $D$ has numerical rank two, the pair passes.
If fewer than two singular values exceed $\eta s$, the projection may
have hidden a direction. Factor $W=U\Sigma V^\dagger$. In the orthonormal
right basis $Q_R V$, the shifted operator acts as $H$ with
$U^\dagger D V=\Sigma H$ by invariance. Divide each row by its principal
cosine to recover $H$. This retains the left projection to suppress
leakage from the approximate right subspace.

An isolated Jordan doublet gives rank one in $H$, whereas a resolved
split gives rank two. A semisimple doublet at $\lambda$ gives
$H=(\lambda-\mu)I$ even with an inaccurate midpoint. If exactly one
singular value of $H$ exceeds $\eta s$, fit $c=\operatorname{tr}(H)/2$
and raise `ValueError` if $\lVert H-cI\rVert_F>\eta s$. The diagnostic
assumes isolated doublets and cannot distinguish defects from splittings
below numerical resolution.

Oblique projectors can amplify errors in the computed columns. For the
right basis $X$, solve $XE=AX-X\operatorname{diag}(\lambda)$. To first
order, the off-block residual of $X+XC$ vanishes for
$C_{ij}=E_{ij}/(\lambda_j-\lambda_i)$ across distinct projector blocks.
Set $C_{ij}=0$ inside each block to avoid division by small or zero gaps.
Normalize the updated columns and repeat the rank check. Apply the same
step to the left basis with $A^\dagger$ and conjugated roots.

After checking each diagonal overlap, solve $(L^\dagger R)B=L^\dagger$
with the full overlap. This includes small cross-block terms that can spoil
closure for oblique projectors. One correction $B\gets B+(I-BR)B$ squares
the duality residual $I-BR$ in exact arithmetic. The returned blocks hold
$(R_C,B_C,H_C)$ with $H_C=B_C A R_C$. Thus $B_C R_D=\delta_{CD}I$
for equal block sizes, with rectangular zeros between unequal blocks.
The projector $R_C B_C$ is independent of the basis within the block.
The exact double root is semisimple. Individual vectors there are arbitrary.
Keeping the full reduced matrix preserves the small splitting in the other case.

The pair projection, basis residuals, dual correction and reduced matrices
use `numpy.clongdouble` accumulation to limit cancellation. The dense solves
and returned arrays use complex double precision. The scaled checks rely on
a platform where `longdouble` has more mantissa bits than `double`.

`response(blocks, z)` uses $A R_C=R_C H_C$ and closure to evaluate
$\sum_C R_C(zI-H_C)^{-1}B_C$. It solves the adjoint systems separately
with $\bar z I-H_C^\dagger$ and right-hand sides $R_C^\dagger$.
Stack the solved rows in block order and multiply by the concatenated
right or left basis once per response. Block multiplication sums the same
terms without forming a full response matrix for each block.
Grouping costs $O(n^2)$ work. The dense calculation costs $O(n^3)$ work
plus $O(n^2)$ work per candidate pair and uses $O(n^2)$ storage.
No numerical inverse is formed.

All comparisons require finite values, zero relative tolerance and maximum
absolute error at most $10^{-12}$. They cover the spectrum, both
eigen-equations, stacked $BR=I$, both sets of projectors, closure,
idempotence, cross-block annihilation, commutation with the corresponding
operator, and the response and its adjoint. Replacing the dual with
$R^\dagger$ must break closure by more than $10^{-3}$ on the split case.

## Method references

- PySCF 2.15.1, `pyscf/cc/eom_rccsd.py`, `kernel` (33–83) and
  `eeccsd_left_eigenvectors` (1750–1796) motivate grouping roots and solving
  for dual rows. Its singlet metric and molecular action are specific to
  that problem. The analytic matrices above supply the numerical reference.
- SciPy 1.18.1, `scipy/linalg/_decomp.py`, `eig` (67–77, 244–251) gives
  $A^\dagger L=L\bar D$ alongside $AR=RD$.
- NumPy 2.6.0, `numpy/linalg/_linalg.py`, `solve` (374–465),
  `svd` (1641–1823) and `qr` provide the dense solves, singular values and
  orthonormal bases.
