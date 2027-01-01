# Transverse spin flips on a six-site ring

This CPU research example finds the poles with nonzero weight in the
spin-lowering response per site. It treats a fully polarized, periodic Stoner
model with a static local ladder vertex. Its checks apply to this finite model
only. They establish neither a material spectrum nor a thermodynamic limit.

## Run

From the checkout root in the offline research environment, run the dense
reference in its own process, run the tests and inspect the scalar solution.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-bse-spin-flip/pin.py
bash qc_research/check.sh r98-bse-spin-flip
PYTHONPATH=qc_research/r98-bse-spin-flip "$py" -B - <<'PY'
from ladder import SpinFlipLadder

uniform = SpinFlipLadder(0)
print(uniform.solve(4.0))
print(uniform.solve(3.0))
print(uniform.solve(2.0**-42))
energies, weights = SpinFlipLadder(1).solve(4.0)
print(energies, weights)
PY
```

The integer momentum index gives \(q=2\pi\,\mathrm{index}/6\) modulo
\(2\pi\). Each call to `solve(J)` returns two aligned arrays of ascending
energies in eV and dimensionless weights. Reuse the same ladder to vary the
positive vertex \(J\) in eV while keeping the bare gaps fixed. The solver
converts real scalar inputs, including NumPy integers and floats, to double
precision before arithmetic and rejects complex vertices.

## Model and independent reference

Take \(N=6\), \(k=2\pi n/N\) and \(\epsilon(k)=-2t\cos k\) with
\(t=0.25\) eV. Occupy only the up states \(n=-1,0,1\). The spin imbalance
per site is \(m=3/N\), so \(U=4\) eV sets \(\Delta=Um=2\) eV.
Flipping an up electron into the down band costs
\(d_k=\Delta+\epsilon(k+q)-\epsilon(k)\).

The normalized plane waves give the same local coupling \(-J/N\) between
every pair of flips. For \(b=\mathbf{1}/\sqrt{N}\), the Hamiltonian is
\(H=\mathrm{diag}(d)-Jbb^T\). A normalized eigenvector \(v\) carries
weight \(|b^Tv|^2=|\sum_k v_k|^2/N\). Completeness gives total weight
\(b^Tb=m\).

[pin.py](pin.py) uses NumPy 2.6.0 `numpy.linalg.eigh` on the full real
symmetric matrix and prints each input and all eigenpairs' energies and
weights as JSON lines. Its gaps come directly from the cosine values.

- At \(q=0\) the gaps are all 2 eV. The uniform state has energy
  \(\Delta-Jm\) and weight 0.5. Both orthogonal states at 2 eV are dark.
  The Goldstone pole is at zero for \(J=U\). Changing only \(J\) to 3 eV
  moves it to +0.5 eV and must fail the same zero-energy check.
- At \(q=\pi/3\) the band shifts are \((-0.25,0.25,0.50)\) eV.
  The third reference record gives three visible poles for \(J=4\) eV.
  [The tests](test_spin_flip.py) pin all three energies and weights.

## Scalar ladder

The rank-one inverse gives the projected resolvent

\[
 b^T(H-\omega I)^{-1}b=\frac{\chi_0}{1-J\chi_0},\qquad
 \chi_0(\omega)=\frac{1}{N}\sum_k\frac{1}{d_k-\omega}.
\]

[ladder.py](ladder.py) groups equal gaps with their multiplicities.
The denominator decreases strictly between distinct gaps since
\(\chi_0'=\sum_k(d_k-\omega)^{-2}/N>0\). The first root lies between
\(\min d-Jm\) and the first gap. Each pair of adjacent distinct gaps brackets one more root.
The solver extends the lower bound by \(10^{-12}\) eV and steps one
floating-point value into each interval at a gap. SciPy 1.18.1
`scipy.optimize.brentq` uses absolute and relative tolerances of
\(10^{-14}\) eV and \(10^{-14}\), respectively, including at zero momentum.
At an exact pole \(E\), \(\chi_0(E)=1/J\). The solver evaluates the
weight as \(\chi_0(E)^2/\chi_0'(E)\) using the same inverse offsets
\(1/(d_k-E)\) in both sums. At zero momentum the common offset cancels,
so the weight stays at 0.5 even when the energy error is appreciable
compared with \(2-E\). No dark-state cutoff or broadening is needed.

For \(g\) distinct gaps and \(r\) evaluations per root on average, a
solve uses \(O(rg^2)\) work and \(O(g)\) storage. The checks use absolute
tolerances of \(10^{-12}\) eV for energies and \(10^{-12}\) for weights
and their sum, with zero relative tolerance. The uniform sum-rule check includes
\(J=2^{-32}\) and \(2^{-42}\) eV.
For very weak coupling a pole may lie too close to a bare gap to resolve
accurately in double precision.
