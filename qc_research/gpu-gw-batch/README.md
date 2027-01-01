# GW screening in frequency blocks

This CPU simulation checks the memory layout of the correlation part of the
inverse dielectric matrix. It uses a real, gapped, closed-shell system at Γ
in a Coulomb-orthonormal auxiliary basis. It stops at the screening matrix
used to form the correlation interaction. It excludes finite-size
corrections, other momenta, self-energies and device execution.

## Run from the worktree root

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/gpu-gw-batch "$py" -B - <<'PY'
import numpy as np
from gw_batch import screen

u = np.array([1.2, 0.0, 1.2])
s = screen([-0.5, 0.5], [[[np.sqrt(5 / 16)]]], u, block_size=2)
np.testing.assert_allclose(s[:, 0, 0], -1.25 / (u**2 + 2.25), rtol=0, atol=2e-15)
print(s.shape, s[1, 0, 0])  # (3, 1, 1) and -5/9 to roundoff
PY
bash qc_research/check.sh gpu-gw-batch
```

`screen(energies, factors, frequencies, block_size)` accepts finite real inputs.

- `factors[P,i,a]` has shape `[A,nocc,nvir]` and units √Ha. All axes are nonempty.
  The decimal calculation and rational reference retain integer factors
  even when a neighboring value is a float in a Python list or tuple.
  Both use the original integer ratios of extended-precision floating
  factors. The decimal calculation caches the exact coefficients so that
  a later frequency can use more precision than the first.
- `energies` lists the occupied orbital energies followed by the virtual ones
  in Ha. Each virtual energy must exceed every occupied energy. The batch
  calculation subtracts integer energies exactly, including Python integers
  outside the 64-bit range. For mixed integer and
  floating lists or tuples it takes the exact ratio of each original value
  before subtraction. Floating arrays use the wider of their input precision
  and float64. The resulting gaps are converted to float64. A common shift
  leaves screening unchanged when the supplied energies retain the same
  gaps. Rounding that occurred before passing an array cannot be undone.
- `frequencies` lists the nonnegative values of $u$ in Ha for $iu$.
  The output preserves the order and duplicates of this nonempty vector.
- `block_size` accepts positive Python integers and signed or unsigned NumPy
  integer scalars. Booleans and durations raise `ValueError`. A short final
  block needs no padding.

The dimensionless result is a C-contiguous float64 array of shape `[F,A,A]`,
where $F$ is the number of frequencies. Element `[f,P,Q]` has zero-based
offset `(f*A + P)*A + Q` in doubles. Invalid shapes and values raise
`ValueError`. Choose scales for which the intermediate squares and products
fit in float64.

## Calculation

For $T=n_{occ}n_{vir}$ transitions, flatten $t=i n_{vir}+a$ with $a$ fastest.
Let $L_{Pt}$ denote the factors and $d_t=\epsilon_{n_{occ}+a}-\epsilon_i$.
Spin and the two time orderings give

$$
c_t(u)=\frac{-4d_t}{u^2+d_t^2},\quad
\Pi=L\,\mathrm{diag}(c)\,L^T,\quad
S=(I-\Pi)^{-1}-I.
$$

For each frequency block the CPU path forms
$W=L\,\mathrm{diag}(\sqrt{-c})$ and $G=WW^T=-\Pi$. It solves
$(I+G)S=-G$ with all columns as right-hand sides, then averages the
result with its transpose to remove roundoff asymmetry. This retains the
high-frequency tail without subtracting nearly equal matrices.

The smallest eigenvalue of $I+G$ is at least one, so
$1+\lVert G\rVert_\infty$ bounds its spectral condition number.
When this bound times float64 machine epsilon exceeds $2\times10^{-15}$,
the CPU path instead takes the thin SVD $W=U\Sigma V^T$. Since
$\Pi=-U\Sigma^2 U^T$, the screening vanishes outside the column space
and has eigenvalues $-\sigma^2/(1+\sigma^2)$ within it. We compute

$$
Y=U\,\mathrm{diag}\left(\frac{\sigma}{\sqrt{1+\sigma^2}}\right),
\qquad S=-YY^T.
$$

This keeps the identity contribution separate from large polarization
modes at small gaps. The absolute SVD error can still scale with
$\sigma_{\max}$. At 8 the float64 spacing is already about
$1.8\times10^{-15}$. For $\sigma_{\max}>8$ we recompute that frequency
using decimal arithmetic, multiplying each original column by its scale
in extra precision to preserve linear dependencies. Start with $S=0$.
For each scaled column $x$, the Sherman–Morrison update for adding
$xx^T$ to $I-\Pi$ is

$$
v=x+Sx,\qquad S\leftarrow S-\frac{vv^T}{1+x^T v}.
$$

We allow 34 significant digits plus twice the number of integer digits in
$\sigma_{\max}$ for cancellation at the squared scale, then round to float64.
The calculation uses a private decimal context with round-to-nearest,
ties-to-even. It preserves the caller's flags and traps.
Forming $G$ costs $O(A^2T)$ per frequency. The direct solve costs $O(A^3)$.
With $r=\min(A,T)$ the SVD and projection cost $O(ATr+A^2r)$
plus $O(TA^2)$ decimal operations per recomputed frequency. For
$B=\min(F,\mathrm{block\_size})$ the working arrays use $O(B(AT+A^2))$
space in addition to inputs and the $O(FA^2)$ output.

## Independent checks

Run the offline pin in the same shell with PySCF available.

```bash
"$py" -B qc_research/gpu-gw-batch/pin_gw_batch.py
```

Each JSON line gives the inputs, library versions, full PySCF matrix stack
and errors against both scalar and exact references for one model.
Keep this output outside Git.
Only the pin command imports PySCF.

The scalar reference enumerates orbital pairs using exact energy
differences and forms $K=L^T L$ once. With $D=\mathrm{diag}(\sqrt{-c})$,
it takes a Cholesky factorization $I+DKD=RR^T$ one frequency at a time.
Solving $RY=DL^T$ gives $S=-Y^TY$ by the transition-space Dyson equation.
This costs $O(T^2A)$ setup and $O(T^3+T^2A+TA^2)$ work per frequency.
It uses $\lVert I+DKD\rVert_\infty$ as its own condition bound. The bound
times machine epsilon is a precision guard for both solves. Independent
checks below measure the actual errors.

When the scalar guard exceeds $2\times10^{-15}$, and unconditionally
for both offline pin decks, the exact reference uses integer ratios of
the original factors and float64 frequencies. It solves $(K-C^{-1})X=L^T$ with
$C=\mathrm{diag}(c)$ by Gauss–Jordan elimination. The positive diagonal
of $-C^{-1}$ makes every pivot positive.
Here $X=-\chi L^T$ for the Dyson response $\chi=C+CK\chi$, so
$S=-LX=\Pi+\Pi S$. Solving for the projection directly avoids cancellation
between large entries of $\chi$ for repeated transitions. Only the final
matrix is rounded to float64. The $O(T^3+T^2A+TA^2)$ rational operations per
frequency and growing integer sizes limit this reference to small decks.

The [GW fixture](../fixtures/gw/test_gw.py) supplies the models. Its
two-level case has $d=1$ Ha and $K=5/16$ Ha, giving
$S=-4dK/(u^2+d^2+4dK)$ with absolute tolerance $2\times10^{-15}$.
The same tolerance applies to integer inputs with $d=K=1$ and $u=2$
($S=-4/9$), and to the static rank-one case $L=(1,1)^T$ with
$d=10^{-15}$ Ha, where every entry equals $-4/(8+d)$ in atomic units.

The static two-level check compares both paths with $-4K/(d+4K)$ before
and after a common shift. A gap of 3 Ha with $K=1$ Ha gives $-4/7$ even
after adding $2^{53}$ or $2^{64}$ Ha to both integers. The same check includes a
floating spectator orbital with zero coupling and a mixed-type pair.
A gap of $3\times 2^{-53}$ Ha
with $K=2^{-54}$ Ha gives $-2/5$ after shifting both extended-precision
energies by 1 Ha. With $d=0.01$ Ha and $K=1$ Ha the batch result must
remain $-4/4.01$ even when the caller traps float conversions or inexact
arithmetic. Each check uses the same absolute tolerance of $2\times10^{-15}$.

For two unit gaps, take $L$ with diagonal $a+1$ and off-diagonal $a$
where $a=2^{53}$. Since $L(1,-1)^T=(1,-1)^T$, the static polarization
eigenvalue on that vector is $-4$. Both paths must give
$S(1,-1)^T=(-4/5,4/5)^T$ within $2\times10^{-15}$. Converting the
coefficients to float64 before the high-precision solve erases this mode.

The same check uses extended-precision factors with diagonal $1+h$,
off-diagonal 1 and gaps $h^2$. It uses $h=2^{-53}$ where `longdouble`
has extra precision and $h=2^{-52}$ elsewhere. The factor eigenvalue $h$
gives the same static polarization $-4h^2/h^2=-4$. Evaluating $u=h/4$
first exercises reuse of the cached columns across frequency blocks.

A rank-one column $x=(1,2)^T$ with gap $d=0.01$ Ha gives
$S=-4dxx^T/(u^2+d^2+4dx^Tx)$. The interleaved grid repeats 0, 0.1 and
1 Ha across blocks to check that each solve writes to its original slot.

For two identical unit transitions the static scalar result is $-8/(8+d)$.
With two columns $(1,1)^T$ at gap $d$ and a column $(1,-1)^T$ at unit gap,
the static screening eigenvalues are $-16/(16+d)$ and $-8/9$. The tests
check both orbital orders at $d=10^{-15}$ and $10^{-32}$ Ha with absolute
tolerance $2\times10^{-15}$, including a repeated zero frequency across blocks.

The seed-92 case has five auxiliary functions and six transitions. Tests
compare every entry to the scalar solve at absolute tolerance $2\times10^{-14}$,
with zero relative tolerance throughout. Swapping the 0 and 10 Ha matrices
must fail the same comparison even when shape and strides are unchanged.

The offline reference uses PySCF 2.15.1
`pyscf/gw/gw_ac.py::get_rho_response` and
`pyscf/gw/utils/gw_np_helper.py::get_id_minus_pi_inv_minus_id`.
For a single real Γ block the conjugated momentum sum in
`pyscf/pbc/gw/krgw_ac.py::get_rho_response` reduces to the real contraction
above with unit weight. See Zhu and Chan, [Eq. 24](https://doi.org/10.1021/acs.jctc.0c00704).
