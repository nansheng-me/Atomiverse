# Dipole sum rules for a finite TDA-BSE singlet

This CPU example checks spectral closure in a synthetic closed-shell Γ-point
model. It tests whether all four transitions retain their combined dipole
weight and oscillator strength under Lorentzian broadening. The finite basis
and supplied dipoles give no estimate of band convergence or the physical
electron-count sum rule.

## Offline replay

Run in Bash from the worktree root in the prepared research environment.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH="$PWD/qc_research" "$py" -B qc_research/r98-bse-sumrule/pin.py
bash qc_research/check.sh r98-bse-sumrule
PYTHONPATH="$PWD/qc_research:$PWD/qc_research/r98-bse-sumrule" "$py" -B - <<'PY'
from pin import DIPOLES, singlet
from resolvent import Resolvent, moments

response = Resolvent(singlet()["h_singlet"], DIPOLES)
print(response(0.8 + 0.02j))
print(moments(response, radius=2, nodes=64))
PY
```

The pin prints one JSON record with the inputs, complete spectrum, weights,
strengths, moments, sums and library versions. The last command prints the two
complex responses and the first five Laurent coefficients.

## Model and reference

The orbital energies are $(0,1/2,1/2,7/8,7/8)$ Ha. Only orbital 0 is occupied.
The only nonzero integrals are $K_{ab}=(0a|0b)$ and their pair symmetries.
Each entry of $\left(\begin{smallmatrix}2&1\\1&1\end{smallmatrix}\right)/32$
Ha specifies a constant two-by-two block of $K$. Spatial length dipoles $d$
in virtual-fastest order are two copies of $(1/2,0,0)$ followed by two of
$(1/4,1/4,1/4)$ bohr.

[The fixture's solve](../fixtures/bse/bse.py) factors
$\operatorname{diag}(\Delta/4)+K=LL^T$ for the gaps $\Delta$, solves
$LB=V_{0a,pq}$ and forms $W=V-B^TB$ in pair space. Here $W_{00,ab}=0$,
so the singlet Hamiltonian is $H=\operatorname{diag}(\Delta)+2K$.
Use every eigenpair $(E_s,U_s)$ of this real symmetric matrix, including
the dark states. A lowest-root subset cannot establish closure.

For unit eigenvectors use $D=\sqrt{2}d$ once. This follows the length gauge
in PySCF 2.15.1, module `pyscf.tdscf.rhf`. Its `TDA.kernel` uses
$X=U/\sqrt{2}$, `transition_dipole` and `_contract_multipole` contract
with $2X$, and `oscillator_strength` supplies the factor $2/3$. PySCF fixes
the convention only. The pin projects all three columns once, giving
$w_s=\|(U^TD)_s\|^2$ and $f_s=2E_sw_s/3$.

## Exact checks

Normalized differences within each pair annihilate $D$ and are dark at
$1/2$ and $7/8$ Ha. In the normalized pair-sum basis the bright block and
projected dipoles are

$$
A=\begin{pmatrix}3/4&1/8\\1/8&1\end{pmatrix},\qquad
P=\begin{pmatrix}1&0&0\\1/2&1/2&1/2\end{pmatrix}.
$$

The bright poles are $(7\pm\sqrt{2})/8$ Ha. Completeness gives
$M_k=\sum_s w_s E_s^k=\mathrm{tr}(P^TA^kP)$. From $M_0=7/4$, $M_1=13/8$
and the characteristic polynomial of $A$,
$M_{k+2}=7M_{k+1}/4-47M_k/64$. Thus $M_2,M_3,M_4$ are
$399/256,1571/1024,25235/16384$. Flipping just the second dipole row at
fixed $H$ preserves $M_0$ but puts weight 1 into the first dark mode.
The strength sum drops from $13/12$ to $5/6$, so both original checks must fail.

## Independent shifted solves

For each complex shift $z$, the callable in [resolvent.py](resolvent.py)
solves $(zI-H)X=D$ with three right-hand sides. It returns

$$
G(z)=\mathrm{tr}(D^TX)=\sum_s\frac{w_s}{z-E_s},\qquad
Q(z)=\frac23\mathrm{tr}((HD)^TX)=\sum_s\frac{f_s}{z-E_s}.
$$

Precomputing $HD$ avoids cancellation in $zG-M_0$ far from resonance.
For $n$ transitions the dense solve costs $O(n^3)$ per shift and uses
$O(n^2)$ matrix storage. Any callable returning the same pair supports the
moment and area checks.

- At $z=\omega+i\eta$, both densities are minus the corresponding imaginary
  part divided by $\pi$. Each pole contributes a unit-area Lorentzian times
  its residue. Weighting by $E_s$ keeps the strength area finite. The tests
  compare both complex responses at all pole centers and four other energies
  for $\eta=0.02,0.08,0.25$ Ha within $2\times10^{-12}$.
- The unbroadened $G$ has coefficients $M_k$ at $z^{-k-1}$. Average
  $z^{k+1}G(z)$ on 64 and 128 equally spaced nodes at radius 2 Ha, reusing
  each solve for all five orders. For $r=\max_s E_s/2$, aliasing at 64 nodes
  is bounded by $M_k r^{64}/(1-r^{64})<2.5\times10^{-18}$ before roundoff.
  The complex tolerance is $5\times10^{-13}$. Lorentzian tails preclude
  ordinary higher moments of the broadened lines.
- SciPy `quad` integrates both densities over the whole real line at each
  width. The areas must equal $7/4$ and $13/12$ and remain unchanged across
  widths within $10^{-10}$. Integration warnings fail the test. The estimated
  quadrature errors must be below $5\times10^{-11}$ and describe numerical
  integration alone. All comparisons use absolute tolerances.
