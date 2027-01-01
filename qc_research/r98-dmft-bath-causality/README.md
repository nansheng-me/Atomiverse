# Matrix bath causality on a finite Matsubara grid

This CPU research example checks whether sampled hybridizations rule out a
positive bath spectral measure. From the checkout root, run the independent
analytic pin, the scoped tests and a one-orbital example with the runner's Python.

```bash
source <(grep '^py=' qc_research/check.sh)
slug=r98-dmft-bath-causality
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
import numpy as np
from bath import check_bath

z = np.array([1j, 3j])
delta = (1 / (z - 1))[:, None, None]
spectrum, violation = check_bath(z, delta)
print(spectrum[0], violation)  # Zero within roundoff, False
PY
```

Supply a nonempty vector of finite nodes $z_j=i\omega_j$ with $\omega_j>0$
and finite samples of shape `(len(z), m, m)` for $m>0$ orthonormal orbitals.
Both inputs use eV. The detector takes no pole data. It returns the ascending
dimensionless spectrum and flags a violation when the minimum eigenvalue of
the Pick matrix for the supplied samples is strictly below $-10^{-12}$.
At the boundary use the flag, since a rounded eigenvalue can lose the
distinction. Invalid grids or shapes raise `ValueError`. Arithmetic overflow
raises an error so that it cannot hide a violation.

## Why the test works

For $\Delta(z)=\int dM(E)/(z-E)$, subtract the adjoint at a second node and
cancel the frequency difference. With $f_j(E)=1/(z_j-E)$ this gives

$$
K_{ij}=-\frac{\Delta(z_i)-\Delta(z_j)^\dagger}{z_i-\overline{z_j}}
      =\int f_i(E)\overline{f_j(E)}\,dM(E).
$$

A positive matrix measure makes $K$ positive semidefinite because the
integrand is the tensor product of $ff^\dagger$ and a positive matrix measure.
A negative mode beyond tolerance excludes such a representation. Passing this
necessary test leaves causality between samples and high-frequency behavior
unresolved. The absolute tolerance is for these scales and exact samples.
No noise model or analytic continuation is included.

`pick_matrix` broadcasts the divided differences in complex128 with indices
$(i,\alpha,j,\beta)$, grouping each frequency with its orbital. For numerator
$A=\Delta(z_j)^\dagger-\Delta(z_i)$ and $D=\omega_i+\omega_j$, the real
and imaginary parts are $\operatorname{Im}(A)/D$ and $-\operatorname{Re}(A)/D$.
Separate real divisions avoid rounding an intermediate complex reciprocal.
`check_bath` checks Hermiticity and calls `numpy.linalg.eigh`. For $n$
frequencies and $m$ orbitals, put $N=nm$. Assembly and storage cost $O(N^2)$
and dense diagonalization costs $O(N^3)$.

### Resolving the sign near the cutoff

Let $c=-10^{-12}$ and $s$ be the largest absolute eigenvalue. When the
estimated minimum lies within $8N\epsilon s$ of $c$, double precision
roundoff in assembly or diagonalization can change the verdict. We recompute
the differences and frequency sums from the input samples and nodes in
extended precision before dividing. This leaves $c$ fixed.
We take all eigenvectors $Q$ within $\sqrt{\epsilon}s$
of the minimum to include nearly degenerate modes. We form
$Q^\dagger(KQ-cQ)$ in extended precision and diagonalize its Hermitian part
in double precision. Rayleigh–Ritz gives the low eigenvalues relative to $c$
on a smaller scale. The guards are roundoff estimates, not rigorous bounds.

If a refined eigenvalue crosses an unrefined neighbor, `check_bath` sorts
the combined spectrum before returning it. This leaves the sign test unchanged.

If the sign remains ambiguous after accounting for both precision levels,
we rebuild $K-cI$ using exact rational arithmetic on the binary64 components
of the original samples, nodes and cutoff.
The real representation acting on stacked real and imaginary parts preserves
the quadratic form. Each positive pivot $p$ leaves a Schur complement
$A-vv^T/p$. A negative pivot or a zero pivot coupled to another row proves
a negative direction. An isolated zero is allowed. This takes $O(N^3)$
rational operations with potentially large numerators and denominators.
It can be expensive on large grids, especially when `longdouble` has no
extra precision. The test cannot recover precision lost before sampling.

For example, at one node with $\Delta=-iL$ and Hermitian $L$, $K=L/\omega$.
For $L=182(1,3)^T(1,3)$ and $\omega=91/8192$, the minimum is zero.
For diagonal entries 6, both off-diagonal entries $x=6+2^{-50}$ and
$\omega=3/8192$, the antisymmetric mode has eigenvalue
$(6-x)/\omega\approx-2.4253\times10^{-12}$ and triggers the flag.

At $z=i/128$ eV, $\Delta=-128i$ eV times the three-by-three all-ones matrix
gives eigenvalues $(0,0,49152)$. With the same prefactor on $(1,3)^T(1,3)$,
reducing the magnitude of the first diagonal sample by one floating-point
step gives a Rayleigh quotient $-9\,2^{-39}/10$ along $(3,-1)^T$. This is
strictly below the cutoff even if an eigensolver rounds the minimum to zero.

## Independent two-pole regression

At $\beta=\pi$ eV$^{-1}$ take $z=(i,3i)$ eV and poles $+1,-1$ eV with
residues $I$ and $P_-+aP_+$ in eV$^2$. Here
$u_\pm=(1,\pm i)^T/\sqrt{2}$ and $P_\pm=u_\pm u_\pm^\dagger$.
In this basis the two frequency blocks are $F\,\mathrm{diag}(1,r)F^\dagger$
with $r=a,1$ and $F=[f(+1),f(-1)]$. Each column has squared norm $3/5$
and $|\det F|^2=1/25$ in the chosen units. Trace and determinant give

$$
\lambda^2-\frac{3(1+r)}5\lambda+\frac{r}{25}=0.
$$

The pin uses rational coefficients and `math.sqrt` to print all four roots
for each $a$ in one JSON record. The tests form samples in the original
complex basis and compare every eigenvalue with absolute tolerance $10^{-12}$
and zero relative tolerance.

| $a$ | Analytic minimum | Violation |
| --- | ---: | --- |
| $1/4$ | 0.013579192629975978 | No |
| $0$ | 0 | No |
| $-1/4$ | −0.021221445044902615 | Yes |

For $a=-1/4$ the smallest eigenvalues of
$(\Delta^\dagger-\Delta)/(2i)$ are still 0.375 and 0.225 eV.
Each orbital alone sees $r=(1+a)/2=3/8$ and a Pick minimum above 0.0186.
Only the joint test detects the negative mode.

The scalar sign check in [the DMFT fixture](../fixtures/dmft/dmft.py)
(`fk_half`) omits cross-frequency blocks. PySCF 2.15.1
`pyscf/agf2/aux_space.py` uses conjugate coupling products in
`AuxiliarySpace.moment` and a real-axis trace in
`GreensFunction.real_freq_spectrum`. Neither supplies the signed matrix
test, so the analytic quadratics supply the reference.
