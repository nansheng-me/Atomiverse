# Hydrogen energy from a common radial sample

This CPU research example estimates the variational energy of one electron
in the hydrogen potential at several fixed Slater exponents. It uses NumPy
and SciPy with float64 inputs and results, and Python's decimal arithmetic
when the energy needs extra precision. Run from the checkout root offline.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
d=qc_research/r98-qmc-reweight
"$py" -B "$d/pin.py"
bash qc_research/check.sh r98-qmc-reweight
PYTHONPATH="$d" "$py" -B - <<'PY'
import numpy as np
from reweight import HydrogenSample

rng = np.random.Generator(np.random.PCG64(98))
sample = HydrogenSample(rng.gamma(3.0, 0.5, 65536), a=1.0)
for b in (0.8, 1.0, 1.5, 100000):
    result = sample.reweight(b)
    print(b, result.ess, "unreliable" if result.collapsed else result.energy)
PY
```

Supply a nonempty vector of finite positive radii in bohr and finite positive
exponents `a` and `b` in inverse bohr. The sample owns a copy of the radii
and their reciprocals. Each call returns an `Estimate(energy, ess, collapsed)`.
Discard the energy when `collapsed` is true. The flag means fewer than 10%
of the draws remain effective. This heuristic cannot guarantee accuracy.
Values outside the representable range of the inverse radii, log weights or
local energies raise `ValueError`.

## Independent energy reference

In atomic units, $H=-\nabla^2/2-1/r$ and $\psi_b\propto e^{-br}$.
Integrating over angles gives $p_b(r)=4b^3r^2e^{-2br}$. The kinetic
expectation from $|\nabla\psi_b|^2/2$ divided by the norm is $b^2/2$.
Writing $I_k=\int_0^\infty r^k e^{-2br}\,dr=k!/(2b)^{k+1}$, the potential
expectation is $-I_1/I_2=-b$. Hence $E(b)=b^2/2-b$ Hartree.

`pin.py` separately integrates the norm, gradient kinetic and Coulomb terms
using SciPy 1.18.1 `integrate.quad` (the semi-infinite interval uses QUADPACK
`qagie`). It requires absolute disagreement below $10^{-12}$ Hartree.
A finite-basis eigenvalue calculation would optimize a different trial space.

## Estimator and checks

Draw independent radii from $p_a$ using Gamma shape 3 and scale $1/(2a)$.
The radial Laplacian gives $L_b=H\psi_b/\psi_b=-b^2/2+(b-1)/r$.
The ratio $p_b/p_a$ is proportional to $e^{-2(b-a)r}$. Its common prefactor
cancels in the normalized weights. Let $r_*$ be the smallest radius for
$b \ge a$ and the largest otherwise. Subtracting this radius before scaling
preserves small gaps between large log weights and makes the largest
weight one. The largest radius still sets the range check on the original
log weights.

$$
w_i=e^{-2(b-a)(r_i-r_*)},\qquad S=\sum_i w_i,\qquad
\widehat E=(w\cdot L_b)/S,\qquad \mathrm{ESS}=S^2/(w\cdot w).
$$

The warning uses $10S^2 < N(w\cdot w)$ directly so that equal weights
at the 10% boundary do not trigger it.

The float64 calculation divides by $S$ after multiplying the weights by
the local energies. Dividing first can round a tiny weight to zero even
when its product with $1/r$ matters. The calculation allows underflow
locally, including subnormal reciprocals and negligible tail weights,
even when the caller has enabled NumPy underflow traps.

Let $M$ be the largest finite float64. The estimator uses cached reciprocals
when $b \le 2^{53}$ and $N\max(1,b)\max_i(1/r_i) < M/2$.
This leaves room for rounding in the sum since $w_i\le 1$ and the kinetic
term is small compared with $M$ in this range. Even a rounding error of
one subnormal spacing $2^{-1074}$ per weight then contributes less than
$2^{-1074}M/2$ Hartree through the inverse radii, since $S\ge 1$.
Outside these bounds the estimator uses decimal arithmetic directly.
Above $2^{53}$ even $b-1$ can round to $b$.
It also recomputes the energy in decimal when
$|\widehat E| \le (b^2/2)/32$, where cancellation costs at least five bits.

The decimal calculation retains the integer places of $b^2$ plus 50
guard digits. It recomputes the shifted weights and accumulates
$\sum_i w_i L_b(r_i)$ and $\sum_i w_i$ before rounding their ratio
to float64. This costs an extra scalar pass and protects against both
rounding $1/r$ near a zero of $L_b$ and rounding opposite local energies
before averaging. ESS and the warning still use the float64 weights.

At $b=100000009$, rounding the root $2(b-1)/b^2$ to float64 gives a
radius with local energy $-0.07606880096778373$ Hartree. For $a=b=2^{54}$
and radii $1/b$ and $1$, the mean inverse radius is $(b+1)/2$. The energy
is therefore $((b-1)(b+1)-b^2)/2=-1/2$ Hartree.

For example, take $b=3\cdot 2^{53}$ and round $2/b$ to float64 to obtain
$r$. Then $br/2=1-2^{-54}$ exactly, so the local energy is $1/(2r)$,
which rounds to $6755399441055744$ Hartree. At $b=2^{54}$ and $r=2^{-53}$,
the result is $-2^{53}$ Hartree. At $b=2^{512}$ and $r=2^{-512}$, the
result rounds to $2^{1023}$ Hartree even though $b/r$ would overflow.

This change of measure recovers $E(b)$ in the large-sample limit. The
self-normalized estimate can be biased at finite sample size, and estimates
from the same draw are correlated. Processing $K$ targets in sequence costs
$O(NK)$ work and $O(N)$ memory for $N$ radii.

For $c=2b-a>0$, integrating $p_b^2/p_a$ gives $1/\rho=b^6/(a^3c^3)$,
so $\mathrm{ESS}/N$ tends to $\rho$. The normalized squared-weight density
is $p_c$, under which $1/r$ has mean $c$ and variance $c^2$. The asymptotic
standard error is $|b-1|\sqrt{(c^2+(c-b)^2)/(N\rho)}$. For $c\leq0$ the
weight second moment diverges and this formula is invalid.

With PCG64 seed 98, $N=65536$ and $a=1$, the regression uses absolute
energy bounds of five asymptotic standard errors rounded up, or roundoff
for the constant ground-state local energy. All three must remain unflagged.

| Target b | Exact energy (Hartree) | Energy tolerance (Hartree) | ESS check |
| --- | ---: | ---: | --- |
| 0.8 | -0.48 | 0.00273 | ESS/N within 0.02 of 0.823974609375 |
| 1 | -0.5 | 1e-12 | ESS within 1e-9 of N |
| 1.5 | -0.375 | 0.0241 | ESS/N within 0.02 of 0.7023319615912207 |

For these three targets, `pin.sample_moments` checks the same finite draw
independently of the continuum limit. With $x_i=\log(p_b(r_i)/p_a(r_i))$
and $F(x)=\log\sum_i e^{x_i}$, SciPy's `special.logsumexp` gives the
weighted mean of $1/r$ as $\exp(F(x-\log r)-F(x))$ and ESS as
$\exp(2F(x)-F(2x))$. Both the energy in Hartree and ESS divided by $N$
must agree within $10^{-12}$ in absolute value.

At $b=100000$ all unshifted weights underflow on this draw. Require a
finite estimate, ESS within $10^{-12}$ of one and a collapse warning.
No continuum accuracy claim applies to this case.

For the separate arithmetic check, $r=\log(2)(1,2,3)$, $a=1$, $b=1.5$
give weights in the ratio $4:2:1$, energy $-9/8+8/(21\log 2)$ Hartree
and ESS $7/3$. Both must agree within $10^{-12}$ absolute error.
Omitting the factor of two in the exponent must fail that comparison
and miss the energy by more than 0.05 Hartree.
