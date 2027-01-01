# Dark and bright singlet BSE roots

This CPU example uses a finite, real, closed-shell Γ-point model in the
Tamm–Dancoff approximation (TDA). The lowest singlet is dark, the next is
bright, and the highest has the largest oscillator strength. The optical
onset is the **second** root, at 0.46444444444444444 Ha.

## Run from the worktree root

```bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/spec-optics/pin.py
bash qc_research/check.sh spec-optics
cd qc_research
PYTHONPATH=spec-optics "$py" -B - <<'PY'
import numpy as np
from fixtures.bse.bse import solve
from optics import spectrum
from pin import reference

p = reference()
L = p["factor_sqrt_Ha"]
roots = solve(p["eps_Ha"], np.multiply.outer(L, L), p["nocc"])
s = spectrum(roots["singlet"], roots["singlet_vectors"], p["dipoles_bohr"], p["grid_Ha"])
print(s["bright"], s["first_bright_Ha"])
print(s["strengths"], s["absorption_per_Ha"])
PY
```

## Inputs and observable

Supply positive, strictly increasing energies $E_s$ in Ha and orthonormal
real eigenvectors as columns of $C$. Supply the spatial length-gauge
position integrals $D_{ia,x}$ in bohr, one row per occupied–virtual pair
in the [fixture solver](../fixtures/bse/bse.py)'s order (virtual index
fastest), with Cartesian columns x, y, z. The caller is responsible for
normalization and consistent orbital phases. The solver supplies no dipoles.

For a restricted singlet the two spin amplitudes add coherently. In atomic
units the transition moments and dimensionless strengths are

$$
\mu=\sqrt{2}\,C^{\mathsf{T}}D,\qquad
f_s=\tfrac23 E_s\lVert\mu_s\rVert^2.
$$

This follows the length-gauge convention of PySCF 2.15.1
`pyscf/gw/bse.py`, `bse_full_diagonalization` and
`_get_oscillator_strength` with zero de-excitation amplitudes. Changing
a column's sign reverses its moment and preserves its strength.
For each root and nonzero Cartesian dipole column, Python 3.12's `math.sumprod` forms both
products and sums in extended precision on native Python floats. For
$T$ transitions and a unit column $c$, Cauchy–Schwarz gives
$\sum_i |c_i D_{ix}| \leq \sqrt{T}\max_i |D_{ix}|$. If the absolute
projection is at most $\sqrt{\epsilon}$ times this bound, where
$\epsilon=2^{-52}$, cancellation may have lost half the binary64
significand or more. In that case, or when the sum is nonfinite, the
same dot product uses `Fraction` on the original binary64 operands and
rounds only the final projection. Including equality catches products
that underflow when the bound also rounds to zero. If all three moments
round to zero despite nonzero dipoles, the code derives the strength
and its binary scale from the exact rational result. This numerical
check is independent of the brightness threshold.

`spectrum` returns all `strengths`, a Boolean `bright` mask for
$f_s>10^{-10}$, and `first_bright_Ha` (the lowest bright energy among
the supplied roots, or `None`). It samples `absorption_per_Ha` on the
supplied one-dimensional grid in Ha. The positive keyword `eta` is the
Lorentzian half-width at half-maximum in Ha, default 0.005.

$$
A(w)=\sum_s \frac{f_s\eta}{\pi[(w-E_s)^2+\eta^2]}.
$$

Each line integrates to its strength on the real axis. The calculation
keeps powers of two separate until the final multiplication. If the
projected dipole row is $2^p u$ and $E_s=2^e a$, the strength is
$2^{e+2p}(4a/3)\lVert u\rVert^2$. Scaling the row by its largest
component's binary exponent preserves tiny moments when squaring.
`math.fsum` adds the three rounded squares independently of axis order.

For strengths within a relative $\sqrt{\epsilon}$ of $10^{-10}$,
the mask uses exact rational arithmetic on the input binary64 values.
It recomputes $4E_s\sum_x(\sum_i C_{is}D_{ix})^2/3$ before comparing
strictly with $1/10^{10}$. The guard selects which roots need this extra
$O(T)$ work and leaves the cutoff unchanged. Use `bright` for the label.
Both dark and bright lines can have a reported strength of `1e-10`.

If the scaled product predicts a strength of $2^{1023}$ or larger,
the same exact calculation supplies the strength before conversion to
binary64. This prevents intermediate rounding from pushing a finite
line up to $2^{1024}$. For a unit eigenvector at $9/16$ Ha and one
dipole component $d=1.5482003035190314\times10^{154}$ bohr, $3d^2/4$
rounds to the largest finite binary64 value. With $\eta=2^{1023}$ Ha
the peak is $0.6366197723675813$ Ha⁻¹.

For a nonzero strength below $2^{-1022}$, the same rational calculation
rounds the returned stick once. Broadening uses the scaled fraction
$F=f_s/2^b$ and its exponent $b$ separately. A narrow peak can therefore
survive even when the returned stick rounds to zero. For example, take
a unit eigenvector, a single dipole component $2^{-537}$ bohr and
$\eta=2^{-1074}$ Ha. The peak is $4E_s/(3\pi)$ Ha⁻¹ in atomic units.
At $E_s=0.1875$ Ha the returned strength is zero and the peak is
$1/(4\pi)$ Ha⁻¹. At $E_s=1.125$ Ha the stick rounds from 1.5 to 2
times the smallest positive binary64 value, while the peak remains
$1.5/\pi$ Ha⁻¹.

At 0.75 Ha with a unit eigenvector, the squared norm of
$(10,57,90)/10700000$ in binary64 is just below the cutoff. Swapping the
last two components and reversing one sign must leave the line dark.
Increasing the first component by 15 binary64 spacings keeps it dark,
while another quarter spacing in the exact projection makes it bright.

For $f_s=2^b F$ and $\eta=2^h H$, each sample contributes

$$
2^{b+h-2k}\frac{FH/\pi}
{(2^{-k}w-2^{-k}E_s)^2+(2^{-k}\eta)^2}.
$$

Here $k$ is the binary exponent of $\max(|w|,E_s,\eta)$, so the
subtraction cannot overflow. At resonance the difference is zero and
we use $k=h$ to retain even the narrowest width. At each sample we
express the running density as $2^q S$ and the next nonzero line as
$2^r L$. The first line sets the scale. Each subsequent addition uses
$m=\max(q,r)$ and updates the sum to $2^{q-m}S+2^{r-m}L$ at exponent
$m$. Restoring the exponent only after summing preserves the combined
density of tails that individually round to zero. The projected moments,
reported strengths and final density must be finite in binary64.

Before restoring the exponent, we check the magnitude of the full
sum, since several lines can make $S$ exceed one. For samples at or
above $2^{1023}$ Ha⁻¹, we recompute the strengths once from the original
inputs as exact fractions and evaluate the Lorentzian sum at 50 decimal
digits before converting to binary64. For $B$ such samples this adds
$O(TR+BR)$ work and $O(R)$ storage. At $E=w=0.75$ Ha with a unit
eigenvector, a dipole of 25 bohr and $\eta=1.1066609478936803\times10^{-306}$
Ha, the peak $625/(\pi\eta)$ rounds to $1.7976931348623155\times10^{308}$
Ha⁻¹, one spacing below the largest finite binary64 value.

Tails give positive density even at the dark root. The mask never
filters the density. For
$T$ transitions, $R$ roots and $G$ samples, the projections and
line-by-line accumulation cost $O(TR+GR)$ time. Each line uses grid-sized
scratch space, avoiding a full grid-by-root array. Exact projections
require more work per term and use variable-length integers.

## Independent check and limits

[The analytic pin](pin.py) uses a single occupied orbital and
$V_{pqrs}=L_{pq}L_{rs}$. With $u=(3,4,0)^T/5$ and $D=[u/2,0,e_3]$,
the static response $-4/\mathrm{gap}$ reduces screening to
$\kappa=1+4(0.06^2+0.08^2)/0.5=1.08$. Without a quasiparticle shift,

$$
H=\operatorname{diag}(0.5,0.5,0.8)-(0.06/\kappa)I+0.02uu^T.
$$

The combination $(4,-3,0)^T/5$ cancels exactly. The other eigenvectors
are $u$ and $e_3$. With zero-based indices the strengths are
$(0,E_1/3,4E_2/3)$. The pin computes these sticks with rational arithmetic
and samples the negative imaginary part of the two bright poles
$\sum_{s=1}^2 f_s/(w+i\eta-E_s)$ divided by $\pi$.

[The tests](test_optics.py) require absolute errors at most 1e-13 Ha for
energies and onset, 1e-13 for strengths and 1e-11 Ha⁻¹ for the sampled
density, with zero relative tolerance. They reject squaring each pair
before summation and choosing either the lowest or strongest root as onset.
For a unit-strength line at resonance, the tests also check the peak
within one floating-point spacing at half-widths of $10^{-155}$,
$10^{-200}$, $10^{155}$ and $2^{-1025}$ Ha. For the smallest positive
binary64 strength $2^{-1074}$, the same one-spacing check applies at
half-widths $2^{-511}$ and $2^{-1074}$ Ha. The latter peak is $1/\pi$
Ha⁻¹ even though the stick is dark. This also holds for a 3 Ha root
with a projected dipole of $2^{-538}$ bohr. Two off-center checks use
the same one-spacing tolerance. At $\eta=2^{-1074}$ Ha and
$w-E_s=2^{-48}$ Ha with $f_s=2^{-48}$ the tail rounds to
$4.4266437915747\times10^{-310}$ Ha⁻¹. At $-w=E_s=\eta=2^{1023}$ Ha
with a unit dipole the density is $4/(15\pi)$ Ha⁻¹.

Two transition orders with dipoles $(a,b,-a,b)$ and $(a,-a,b,b)$
along one axis must give exactly $b^2$ for a uniform normalized column
at 0.75 Ha. The tests check a bright onset for $b=2^{-14}$ and a dark
line for $b=2^{-537}$, with each peak checked to one spacing.

Two further checks at 0.75 Ha isolate errors in the projection. With
coefficients $1/4,3/4$ on the two nonzero dipoles, the residual
$(3\cdot 2^{-12}-2^{-10})/4=-2^{-14}$ gives strength $2^{-28}$.
Rounding each product first would make this bright line dark. With
64 coefficients of $1/8$, eleven pairs of opposite x dipoles of
magnitude $1.5\cdot 2^{1023}$ cancel even when the positive terms
come first and their partial sum overflows. The y dipoles of $1/8$
give unit strength in both orders.

For $E=2^{1023}$ Ha and $h=\eta=2^{-1074}$ Ha, a uniform column of
4096 coefficients of $1/64$ projects both constant $32h$ dipoles and
alternating $64h,0$ dipoles onto $2048h$ in atomic units. The constant
case has individual products of $h/2$ that round to zero. Both sticks
round to zero and both peaks must agree with $4E(2048h)^2/(3\pi h)$
to one spacing. A four-row case with coefficients of $1/2$ and a single
nonzero dipole $h$ checks the same formula for a moment of $h/2$.

At zero grid energy, 16 lines with $f_s=E_s^2$ and $\eta=2^{-1074}$ Ha must
sum to exactly five binary64 spacings above zero.

Individual brightness labels assume isolated roots. Degenerate subspaces
can rotate. This illustration omits complex orbitals, k-point integration,
antiresonant amplitudes and material-dependent linewidths. Its density is
an oscillator-strength distribution, with no bulk absorption prefactor.
