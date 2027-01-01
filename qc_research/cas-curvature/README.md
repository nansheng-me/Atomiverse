# Orbital stability in CAS(2,1)

Two opposite-spin electrons share one real spatial orbital. With no core and
zero electron repulsion there is one determinant, so CI relaxation is exact.
The CPU diagnostic examines a supplied orbital. It performs no optimization
and does not cover interacting or multiconfigurational systems.

## Try the hidden saddle

Run from the worktree root with the research runner's Python 3.12+ and NumPy.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/cas-curvature "$py" -B - <<'PY'
import numpy as np
from curvature import diagnose

s = 1 / np.sqrt(2)
frame = [[0, s, s], [1, 0, 0], [0, s, -s]]
result = diagnose(np.diag([-2, -1, 1]), frame)
print(result.diagnosis, result.hessian.diagonal(), result.spectrum)
PY
```

The result is `saddle [2. 2.] [-4.  8.]`. Both external axes curve upward,
but their normalized sum points toward the lowest orbital. The slope is zero
at both the middle and lowest orbitals. Only the latter has two positive
modes, 4 and 12 Ha/rad².

## Inputs and interpretation

`diagnose(h, frame)` accepts a finite real symmetric one-body matrix in Ha
and a complete real orthonormal matrix of columns $F=[c,V]$. The first column
is occupied. Both matrices must be square and have the same nonzero size.
The absolute tolerance for symmetry and orthonormality is $10^{-12}$.
The inputs are unchanged. The diagnostic uses the symmetric part of an
accepted floating-point matrix. Integer matrices must be exactly symmetric.

The result holds `slopes` in Ha/rad, the external-coordinate `hessian` and its
ascending `spectrum` in Ha/rad², and a `diagnosis`. With no external orbital
the arrays are empty and the label is `no rotations`. A slope norm above
$10^{-10}$ Ha/rad gives `nonstationary`. Otherwise, using a threshold of
$10^{-4}$ Ha/rad², all modes above the threshold give `minimum`, all below
its negative give `maximum`, and a mode on each side gives `saddle`. Remaining
cases are `soft`, including degeneracy without two resolved signs.

## Directional curvature

For a unit external direction $d$, rotate to $c(t)=c\cos t+Vd\sin t$.
The energy is $E(t)=2c(t)^T h c(t)$. Write $M=F^ThF$ with occupied entry
$a$, coupling vector $b$ and external block $B$. At $t=\pi/4$ the energies
are $E(\pm t)=a+d^TBd\pm2b^Td$. The exact identities are

$$
E'(0)=\frac{E(t)-E(-t)}{\sin(2t)}=4b^Td,\qquad
q(d)=E''(0)=\frac{E(t)+E(-t)-2E(0)}{\sin^2 t}=4(d^TBd-a).
$$

The diagonal is $H_{ii}=q(e_i)$. For each pair of distinct axes,
$H_{ij}=q((e_i+e_j)/\sqrt{2})-(H_{ii}+H_{jj})/2=4B_{ij}$.
The code uses the simplified form $H=4(B-aI)$ so that adding and subtracting
large diagonal terms cannot erase a small coupling.

Adding $\lambda I$ to $h$ adds the constant $2\lambda$ to every energy.
The diagnostic uses the occupied Rayleigh quotient as its energy origin.
For accepted roundoff in the two triangles it computes

$$
w=\tfrac12(hc+h^Tc),\qquad a=\frac{c^Tw}{c^Tc},\qquad r=w-ac.
$$

The slopes are $4V^Tr$ because $V^Tc=0$. Both triangle contributions
enter before rounding, so a midpoint halfway between two representable
numbers cannot disappear from the slope. The code uses Python integers
and exact ratios of floating-point entries, including NumPy `longdouble`,
with `fractions.Fraction` for the occupied contraction, energy and residual.
The frame is float64. The residual is converted to float64 for projection
onto the external axes. This preserves small slopes even when individual
terms in the occupied contraction are large.

The code subtracts $a$ from each diagonal entry exactly, even when a
Python list mixes integer energies with floating-point couplings.
For example, with $F=I$, diagonal $(s,s+1,s+1)$ and only the two external
orbitals coupled by 0.25 Ha, the curvatures are $4(1\pm0.25)$, or 3 and
5 Ha/rad², for both $s=0$ and $s=2^{54}$. Pass the integer entries directly
to `diagnose`. Converting the list to float64 first erases the unit gaps at
the larger shift.

The diagnostic rounds each gap to an integer multiple of the local
`longdouble` spacing (ties to even)
and restores the binary scale with `numpy.ldexp`. This handles the smallest
normal and subnormal occupied energies without converting the large
numerators and denominators to decimal strings.
It projects the centered Hamiltonian onto the external axes, symmetrizes the
projected block and divides each diagonal by the corresponding squared
column norm in `longdouble`. The Hessian and eigensolve use float64.
The extra precision available in `longdouble` depends on the platform.
The calculation cannot recover gaps already lost in the supplied inputs
or reliably resolve every gap in an ill-conditioned spectrum.

The exact occupied calculation takes $O(n^2)$ arithmetic operations.
The cost per operation depends on the integer bit lengths, so this
diagnostic is intended for small matrices.
Dense projections, the frame check and the symmetric eigensolve cost $O(n^3)$ for $n$
orbitals. Hessian assembly and storage cost $O(n^2)$. The one-determinant
model needs neither a four-index tensor nor a matrix exponential.

## Independent check

```bash
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/cas-curvature/pin.py
bash qc_research/check.sh cas-curvature
```

The [analytic example](../../tests/cpu/scf/test_casscf.cpp#L475-L510)
in `CasscfCycle.LowestCurvatureClassifiesStationaryOrbitals` supplies the
Hamiltonian and gap formula. The [scalar pin](pin.py) sorts
$4(\epsilon_j-\epsilon_i)$ for $j\ne i$ and weights these gaps by squared
direction components. It emits one JSON line per occupied orbital and
external frame without calling the diagnostic. The tests require finite
values, exact labels, zero relative tolerance and absolute errors at most
$10^{-12}$ Ha/rad for slopes and $10^{-11}$ Ha/rad² for curvatures.
The rotated saddle must pass the spectrum check and its diagonal alone
must fail the same check.

For well-scaled stationary examples, `pin.stationary_derivatives(h, frame)`
requires finite real inputs, matching nonempty square matrices, a complete
orthonormal frame and a symmetric Hamiltonian. The absolute tolerance for
orthonormality and symmetry is $10^{-12}$. A missing external axis could
hide a nonzero slope. The reference evaluates $2V^T(h+h^T)c$ directly
using `fractions.Fraction` on the Hamiltonian entries and float64 frame.
Only the completed slopes are rounded to float64. This check is
independent of the occupied residual. For the dense eigensolve the
reference subtracts $h_{pp}I$ from $(h+h^T)/2$ before conversion to
float64, choosing $p$ with largest $|c_p|$. This removes a common
diagonal shift without changing the gaps.
For eigenvectors $U$, it normalizes the columns of $U^TV$ to obtain
the external directions $W$ in the eigenbasis. With $D$ the diagonal
matrix of gaps $4(\epsilon_j-\epsilon_i)$, it returns the slopes,
$W^T D W$ and the sorted gaps with the occupied entry removed.
It requires a slope norm at most $10^{-12}$ Ha/rad. This independent
$O(n^3)$ reference is checked against all six scalar cases.
