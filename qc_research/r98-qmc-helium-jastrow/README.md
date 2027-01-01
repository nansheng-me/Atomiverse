# Helium singlet with a linear Jastrow factor

This CPU research example estimates the energy of two opposite-spin electrons
around a fixed, infinite-mass nucleus of charge 2. All lengths are in bohr
and energies in hartree (Ha). The two energies are variational expectations
for specified trial states. They omit finite nuclear mass and relativistic
effects and retain trial-state error even at infinite sample size.

## Run from the worktree root

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-qmc-helium-jastrow
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
import helium

pair = ((1, 0, 0), (0, 1, 0))
for a in (0.5, 0.0):
    print(a, helium.amplitude(pair, a), helium.local_energy(pair, a))
    print(helium.vmc(65536, a, seed=98))
PY
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
```

The pointwise functions accept Cartesian arrays of shape `(..., 2, 3)`.
The amplitude is unnormalized. Local energy requires nonzero radii and
separation. Use real, finite, nonnegative `a` in inverse bohr and at least two
accepted samples for `vmc`. Its result gives the mean, standard error,
accepted count and proposal count. Python and NumPy real scalar coefficients
are converted to Python floats after validation. Scaled Euclidean norms
preserve small nonzero distances even when their squares underflow.
A subnormal length can still round too coarsely to normalize a vector.
For the angular term, multiply each affected position or displacement by
$2^{52}$ and recompute its length. This exact binary scaling brings even
the smallest nonzero binary64 component into the normal range and cancels
in the unit vector. The radial factors keep the original small distances.

For components above a quarter of the binary64 maximum in magnitude,
divide the affected position by four before computing its norm. The
direction is unchanged and the exponential still rounds to zero. For
the displacement, scale both positions by $q=1/4$ before subtraction
only if a large component differs. Otherwise use $q=1$ so that even a
tiny separation along another axis survives. With $v=qu$, use $q/v$
for $1/u$ and $q/(q+av)$ for $1/J$. Each pair has its own scale.

## Estimator

Write $r_i=|x_i|$, $S=r_1+r_2$, $u=|x_1-x_2|$ and $J=1+au$. The spatial
factor $\Psi=e^{-2S}J$ is symmetric under exchange. At fixed radii the
opposite-spin cusp is $\partial_u\log J(0)=a=1/2$. Choosing $a=0$ preserves
the electron repulsion in $V=-2/r_1-2/r_2+1/u$.

In $H\Psi/\Psi$ the 1s Laplacians cancel the nuclear terms and leave $-4$.
The two Laplacians of $J$ contribute $-2a/(uJ)$. With
$C=(x_1/r_1-x_2/r_2)\cdot(x_1-x_2)/u$, the gradient products add $2aC/J$.
Combining the Coulomb poles before division gives

$$
E_L=-4+\frac{(1-2a)/u+a+2aC}{1+au}.
$$

At $a=1/2$ the pole vanishes. Along a common ray $C=0$, giving the limit
$-3.5$ Ha. At $a=0$ the result is $-4+1/u$.

## Independent draws and sampling uncertainty

For $f=r_1/S$ the radial volume contributes $S^5 f^2(1-f)^2$. Since
$u\le S$, replacing $J^2$ by $(1+aS)^2$ bounds the density. Expanding this
envelope against $S^5e^{-4S}$ gives gamma shapes 6, 7 and 8 at scale 1/4
with relative weights $1,3a,42a^2/16$. Draw $f$ independently from
Beta(3,3) and normalize two independent Gaussian vectors for the directions.
Accept with probability $[J/(1+aS)]^2$ to recover $|\Psi|^2$ exactly.

For $a>1$, divide both $J$ and its envelope amplitude by $a$ before
forming ratios. The weights become $(1/a)^2,3/a,42/16$. The same scale
cancels in the numerator and denominator of $E_L$. This avoids overflow
from squaring large coefficients. The unnormalized amplitude retains its
original scale by multiplying $a$ by $e^{-S}$ before multiplying by $u$.

PCG64 generates independent proposals. There is no burn-in. The work is
linear in proposal count and storage is bounded by batches of 8192 pairs.
Only accepted pairs enter the centered sum of squares $M_2$. The estimated
standard error is $\sqrt{M_2/[N(N-1)]}$. With seed 98 and 65,536 accepted
pairs per state, require agreement within five standard errors and absolute
error below 0.015 Ha for the correlated state or 0.04 Ha for the product.

## Independent numerical checks

[The pin script](pin.py) runs without importing the sampler.

- **Finite differences.** Convert binary64 positions and coefficients
  exactly to Decimal and evaluate the scalar wavefunction with 50-digit
  arithmetic. Apply $(-1,16,-30,16,-1)/(12h^2)$ in each Cartesian
  coordinate to form $-\Delta\Psi/(2\Psi)+V$. Halving $h$ from $10^{-5}$
  bohr changes the fourth-order estimates by less than $4\times10^{-19}$
  Ha on the three nonsingular pairs. Require step agreement within
  $10^{-13}$ Ha and local agreement within $10^{-11}$ Ha. Omitting the
  cross term must fail the latter check on the orthogonal pair.
- **Symmetry and cusp.** Exchange and the product identity must hold within
  $10^{-13}$ Ha. At fixed midpoint on one ray, check the normalized amplitude
  slope at separations $10^{-4}$ and $5\times10^{-5}$ bohr within $10^{-9}$
  inverse bohr. At $10^{-8}$ bohr require $|E_L+3.5|<10^{-8}$ Ha.
- **Quadrature.** Integrate the kinetic quadratic form plus potential.
  For $t=r_1-r_2$, use $x=4S$, $y=u/S$, $z=t/u$. The measure, up to a
  common constant, is $e^{-x}(S^2-t^2)u(Su/4)\,dx\,dy\,dz$. Divide the
  integral of $(4+V)J^2+a^2-2aJC$ by that of $J^2$, using
  $V=1/u-8S/(S^2-t^2)$ and $C=2S(u^2-t^2)/[u(S^2-t^2)]$.
  SciPy supplies Gauss–Laguerre nodes for $x$ and Gauss–Legendre nodes
  on $[0,1]$ and $[-1,1]$ for $y,z$. Orders 4, 8 and 12 give
  $-2.876582278481$ and $-2.75$ Ha to the digits shown. Orders 8 and 12
  must agree within $10^{-12}$ Ha. The product value also follows from
  $-4+5Z/8$ at $Z=2$. Before squaring, the quadrature divides both $J$
  and its derivative by $\max(1,a)$ in binary64. For $a=10^{160}$ the
  normalized factor agrees with $u$ to working precision. In the product
  density, $\langle u^2\rangle=3/2$, $\langle u\rangle=35/32$,
  $\langle u^2/r_1\rangle=9/4$ and $\langle uC\rangle=3/2$ by integration
  of the same measure. Thus the pure $u$ energy is
  $(6-9+35/32+1-3)/(3/2)=-125/48$ Ha.

Step and order differences measure numerical consistency on these inputs.
The Monte Carlo standard error measures sampling uncertainty separately.
