# Stochastic series expansion for one Heisenberg dimer

This CPU example samples the expansion order of two labeled spin-½ sites
with \(H=J\mathbf S_1\cdot\mathbf S_2\), \(J>0\), \(\beta>0\) and
\(\hbar=k_B=1\). Energies are per dimer in the same units as \(J\), and
\(\beta\) has inverse energy units. Summing the spin paths analytically lets
us draw independent orders. This calculation covers only the dimer and
provides no lattice update or performance comparison.

## Run from the research worktree root

Use Bash with the offline research environment loaded. The pin prints one
JSON record with the library versions, spectrum, probabilities, moments,
energies and truncation errors for all three cases.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-qmc-sse-dimer/pin.py
PYTHONPATH=qc_research/r98-qmc-sse-dimer "$py" -B - <<'PY'
from sse import Dimer

model = Dimer(j=2, beta=2, cutoff=26)
counts, energy = model.sample(draws=131072, seed=9802)
print(counts, energy, model.energy, model.tail_bound, model.bias_bound)
PY
bash qc_research/check.sh r98-qmc-sse-dimer
```

The sample returns integer counts indexed by order and an energy estimate.
`model.energy` is the finite-series expectation, and `model.probabilities`
gives its read-only order distribution. The cutoff \(M\) is an inclusive
positive integer. The bounds require \(x=\beta J<M+1\). Use parameters
for which the unscaled weights and bounds fit in float64. The recurrence
raises on numerical overflow or underflow.

## Trace and sampling

In the basis ↑↑, ↑↓, ↓↑, ↓↓ the diagonal is \(J(1,-1,-1,1)/4\) and the
two antiparallel states couple with amplitude \(J/2\). A π rotation of the
second spin about z reverses that sign. For \(C=J/4\), the only nonzero
block of \(A=CI-H_{\rm rot}\) is the antiparallel block with every entry
\(J/2\). Thus \(A/J\) is a nonnegative rank-one projector.
The identity has trace four and \(\mathrm{Tr}(A^n)=J^n\) for \(n\ge1\).
Expanding the exponential gives

\[
Z=e^{-\beta C}(3+e^x),\qquad
w_0=4,\quad w_1=x,\quad w_{n+1}=w_n x/(n+1)\quad(n\ge1).
\]

Normalize by \(W=\sum_{n=0}^M w_n\) to get \(q_n=w_n/W\).
Differentiating the finite log partition function gives
\(E_M=C-\langle n\rangle_q/\beta\). At high temperature these two terms
can round to the same value. Using \(w_1=x\) and \(n w_n=x w_{n-1}\)
for \(n\ge2\) cancels the identity contribution analytically, giving

\[
E_M=C\left(q_M-3\sum_{n=1}^{M-1}q_n\right).
\]

For counts \(h_n\) from \(N\) draws, the sample estimate is
\(C-\sum_n n h_n/(N\beta)\). The sampler sums the orders as integers and
uses exact fractions for the mean order, shift and inverse temperature.
It rounds only the final estimate to float64. This preserves a small
residual when \(\beta C\) rounds to the mean order and avoids overflow
when the order term alone exceeds the float64 range.

The sampler uses NumPy cumulative products and sums, checks normalization
and monotonicity, and sets the last CDF entry to one. Right-sided
`searchsorted` maps PCG64 uniforms to orders. NumPy `bincount` gives the
histogram used in the energy estimate. Setup takes \(O(M)\) work and storage.
Sampling takes \(O(N\log(M+1)+M)\) work and \(O(N+M)\) storage.

## Independent pin and cutoff check

The pin uses NumPy `linalg.eigvalsh` on the physical Hamiltonian and weights
each level by \(e^{-\beta(E_i-E_{\min})}\). It checks the singlet
\(-3J/4\), three triplets \(J/4\), and \(E_\infty=C-Jf\) with
\(f=(1+3e^{-x})^{-1}\). The singlet contributes Poisson orders with mean
\(x\), while triplets contribute only zero. With \(P_n\) the Poisson mass
and \(S_m=\Pr(\mathrm{Poisson}(x)>m)\), the pin uses SciPy
`stats.poisson.pmf` and `sf` to evaluate

\[
T=fS_M,\qquad q_n=\frac{fP_n+(1-f)\mathbf1_{n=0}}{1-T},\qquad
E_M-E_\infty=Jf\frac{S_{M-1}-T}{1-T}.
\]

The last expression follows from \(nP_n=xP_{n-1}\) and preserves small
biases when rounded energies coincide. The sampler instead bounds the
omitted weights and first moments by geometric series. Their successive
ratios are at most \(x/(M+2)\) and \(x/(M+1)\), respectively. Using the
smaller denominator \(W\) and dropping the finite-mean subtraction gives

\[
T\le B_p=\frac{w_{M+1}}{W(1-x/(M+2))},\qquad
0\le E_M-E_\infty\le B_E=\frac{xw_M}{\beta W(1-x/(M+1))}.
\]

The tests use absolute tolerance \(2\times10^{-14}\) with zero relative
tolerance for levels, thermal and finite energies, normalization and each
probability. The tail and bias bounds allow only \(10^{-12}\) relative
slack with no absolute floor. Both bounds must be at most \(10^{-12}\)
for \((J,\beta,M)=(1,1,26),(2,2,26)\). At \((2,2,6)\) the pin gives
a tail of 0.10491 and a bias of 0.23290. The bounds still hold and the
accuracy check must reject this cutoff.

## Seeded regression

For the two cases at \(M=26\), use seeds 9801 and 9802 respectively,
\(N=131072\), \(\alpha=10^{-8}\), \(t=\log(2/\alpha)\) and
\(L=\log(2(M+1)/\alpha)\). Check count conservation and support, then
apply the following limits using the independent finite law.

- The maximum absolute CDF error is at most \(\sqrt{t/(2N)}\)
  (Dvoretzky–Kiefer–Wolfowitz).
- Every absolute bin frequency error is at most
  \(\sqrt{2q_n(1-q_n)L/N}+2L/(3N)\) (Bernstein with a union bound).
- The sampled energy differs from \(E_M\) by at most
  \((\sqrt{2\mathrm{Var}_q(n)t/N}+2Mt/(3N))/\beta\) (Bernstein).
  Add \(B_E\) only for comparison with \(E_\infty\).

Two further negative controls require the same checks to reject normalized
weights with \(w_0=1\) and an energy estimate missing \(C\).
