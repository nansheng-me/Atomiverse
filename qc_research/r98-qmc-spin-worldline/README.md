# Periodic worldlines of a transverse Ising dimer

This CPU research example measures the total kink count $K$ for two labeled
Pauli spins with eigenvalues ±1 and one bond. The Hamiltonian is
$H=-J Z_1 Z_2-\Gamma(X_1+X_2)$. Use consistent energy units with
β = 1.25, J = 0.7 and Γ = 0.8. Each of the M imaginary-time links contributes
one kink per changed spin, including the link from the last slice to the
first. A simultaneous flip contributes two. Each spin must have even parity.

## Reproduce from the checkout root

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
dir=qc_research/r98-qmc-spin-worldline
"$py" -B "$dir/pin.py"
PYTHONPATH="$dir" "$py" -B - <<'PY'
from worldline import sample
for m, seed in ((8, 9808), (32, 9832)):
    mean, variance = sample(m, 32768, seed=seed)
    print(m, mean, variance)
PY
bash qc_research/check.sh r98-qmc-spin-worldline
```

[The sampler](worldline.py) returns the sample mean and unbiased variance
of K for exactly `n` accepted paths. It takes `m >= 1`, `n >= 2`, a PCG64
seed and optional finite `beta > 0`, `j` and `gamma >= 0`. It raises
`RuntimeError` on exhausting `max_proposals` (default 64n). This example
targets moderate parameters where exponentials fit in float64. Rejection
can be inefficient at strong coupling. The validation covers this dimer only.

The sampler and reference calculations convert integer counts to Python
integers and β, J and Γ to Python floats before arithmetic. This prevents
overflow in products such as β|J| when the inputs are narrow NumPy integers.

## Independent paths

With δ = β/M and x = δΓ, draw independent flip bits for both spins with
probability `-expm1(-2x)/2`. Reject odd parity on either spin. Draw both
initial signs uniformly for surviving proposals and apply cumulative flip
parity to obtain the slice spins. The probabilities of a flip and no flip
are respectively sinh(x) and cosh(x) divided by exp(x). Each closed path has
one such description. Accept it with probability

$$
\exp\left(\delta J\sum_{i=0}^{M-1}s_{1i}s_{2i}-\beta|J|\right).
$$

The constant bounds the interaction weight, so the accepted law is the
periodic product of the symmetric transfer entries below. Each trial is
independent. No burn-in or correlation adjustment is needed. Count changes
by rotating the reconstructed spins, then accumulate K and its square.
For P proposals, work is O(PM) and storage is O(BM) with B ≤ 4096.

## Independent reference

[The offline pin](pin.py) uses the four basis states and a counting field t.
For Hamming distance d and $w(s)=\exp(\delta J s_1s_2/2)$,

$$
T_{ss'}(t)=w(s)w(s')\cosh(x)^{2-d}\sinh(x)^d e^{td},
\qquad Z_M(t)=\mathrm{tr}\,[T(t)^M].
$$

The trace closes both lines and retains every thermal state. In a five by
five array B of four by four blocks, superdiagonal r holds the elementwise
coefficient $T(0)d^r/r!$ for r = 0 through 4. Multiplication convolves
coefficients. One binary matrix power gives each raw moment as
$r!\,\mathrm{tr}[(B^M)_{0r}]/Z_M(0)$. This costs O(20³ log M) work and
O(20²) storage. Centralizing gives the variance V and fourth central moment C₄.

In the continuum, the symmetric sector has diagonal ±J and coupling −2Γ.
Its energies are ±R with $R=\sqrt{J^2+4\Gamma^2}$. The remaining levels
are ±J. Thus $Z_\infty=2[\cosh(\beta J)+\cosh(\beta R)]$. Each field
insertion contributes one factor of Γ. Applying $D=\Gamma\partial_\Gamma$
once and twice to log Z gives μ∞ = 1.360148250984133 and V∞ = 2.285002768669926.

At finite M, D applied to log kinetic weight gives x tanh(x) for an
unchanged spin and x coth(x) for a changed spin. Therefore

$$
Q_M=D\log Z_M=2Mx\tanh(x)+\frac{2x}{\sinh(2x)}\mu_M.
$$

At Γ = 0 the coefficient tends to one and all counts vanish. Unresolved
even flips cause first-order bias in the discrete cumulants. The symmetric
split gives second-order error in Q. The pin prints JSON with signed biases
relative to the continuum, including these values rounded for display.

| M | μ − μ∞ | V − V∞ | Q − μ∞ |
|---:|---:|---:|---:|
| 16 | −0.12047910 | −0.23071960 | +0.0011359641 |
| 32 | −0.06134992 | −0.12002749 | +0.0002845541 |
| 64 | −0.03095997 | −0.06123719 | +0.0000711738 |

[The tests](test_worldline.py) require successive absolute Q error ratios
in [3.9, 4.1], final absolute error below 7.2e−5, and the signed estimate
(Q₃₂ − Q₆₄)/3 within 2e−7 of the actual M = 64 bias.

## Sampling checks

For M = 4, scalar enumeration of 256 paths checks Z, μ, V and C₄ at
absolute tolerance 1e−12 and zero relative tolerance. Dropping closure
only in the count changes the mean from 0.92524153 to 0.69393115.
The same assertion must fail and the discrepancy must exceed 0.2.

For N = 32768 accepted paths, each signed residual below is the sample
estimate minus the **finite-M** value. Each absolute bound is six times
its own unrounded standard error, $\sqrt{V/N}$ for the mean and
$\sqrt{[C_4-(N-3)V^2/(N-1)]/N}$ for the unbiased variance.

| M | Seed | Mean residual | Mean SE | Variance residual | Variance SE |
|---:|---:|---:|---:|---:|---:|
| 8 | 9808 | −0.001696 | 0.007529 | −0.034231 | 0.015090 |
| 32 | 9832 | +0.006927 | 0.008128 | +0.004563 | 0.018097 |
