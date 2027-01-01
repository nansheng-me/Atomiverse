# Hydrogen 1s importance sampling

This CPU research example tests whether a Metropolis-adjusted Langevin
algorithm (MALA) preserves the one-electron ground-state distribution of
hydrogen with a fixed nucleus. The exact local energy is constant away from
the origin, so even a biased sampler can give the right energy. The tests
measure radial observables and compare accepted probability fluxes instead.

## Run from the research checkout

The scoped runner selects a local Python with NumPy and SciPy. In Bash, run

```bash
source <(grep '^py=' qc_research/check.sh)
slug=r98-qmc-importance-sampling
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
```

The first Python command prints one independent JSON record. The second
command runs deterministic tests and the stationary sampling regression.
To advance two walkers with the same Python selection, run

```bash
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
import numpy as np
from mala import HydrogenMALA

rng = np.random.default_rng(98)
chain = HydrogenMALA([[0, 0, 0], [1, 0, 0]], h=0.5)
accepted, log_ratio = chain.step(rng.standard_normal((2, 3)), rng.random(2))
print(accepted, log_ratio, chain.radii)
PY
```

For W walkers, pass a finite W by 3 array of positions in bohr. Supply
independent standard normal vectors and one uniform in [0, 1) per walker
on each call. The step returns the acceptance mask and unclipped log ratios.
The `positions`, `radii` and `drift` properties return snapshots. The
float64 implementation caches radii and drifts and updates only accepted
rows. Each step takes O(W) work and storage with no trajectory history.

## Target and proposal

In atomic units, with \(r=|x|>0\), the wavefunction
\(\psi=e^{-r}/\sqrt{\pi}\) satisfies
\((-\nabla^2/2-1/r)\psi=-\psi/2\). Integrating the Cartesian density
\(\rho=e^{-2r}/\pi\) over solid angle gives \(4r^2e^{-2r}\), a gamma
law of shape 3 and scale 1/2 bohr. Thus
\(E[r^k]=(k+2)!/2^{k+1}\) for nonnegative integer k. The first two
moments are 1.5 bohr and 3 bohr², and \(P(r\le1)=1-5e^{-2}\).

The direction of the drift \(\nabla\log\rho/2\) is undefined at the
nucleus. In the proposal only, use \(b(x)=-x/\max(r,\delta)\), so
\(b(0)=0\) and its norm is bounded by 1 in inverse bohr. The default
\(\delta=1/8\) bohr gives a continuous join. Both the cutoff and the
per-coordinate variance \(h\) in bohr² must be finite and positive.
Draw \(y=x+h b_x+\sqrt{h}\,\xi\) with \(\xi\sim N(0,I_3)\).

Construction copies both parameters into float64 scalars. Later edits to
input arrays cannot change the proposal. For a subnormal cutoff and a
walker whose coordinates are all subnormal or zero, the sampler measures
both in units of the smallest positive float64. It computes the drift
before rounding the radius to the nearest representable value in bohr.

Expanding the two Gaussian log densities cancels the normalization and
the squared displacement. Factoring the difference of squared drift norms gives

\[
L=\log\frac{\rho(y)q(x|y)}{\rho(x)q(y|x)}
=-2(r_y-r_x)-\left[y-x+\tfrac h2(b_y-b_x)\right]\cdot(b_x+b_y).
\]

Accept if \(\log U < \min(0,L)\), taking \(\log 0=-\infty\).
Otherwise count the old state again. The accepted flux in either direction
is \(\min(\rho(x)q(y|x),\rho(y)q(x|y))\), which preserves the exact
density even inside the cutoff.

## Checks and limits

* The independent pin uses SciPy 1.18.1 `scipy.stats.gamma` for the
  moments and CDF (`_continuous_distns.py`, `gamma_gen._stats`, `_munp`,
  `_cdf`). It evaluates `multivariate_normal.logpdf` on residuals from
  specified means at covariance \(I_3/2\) (`_multivariate.py`,
  `multivariate_normal_gen.logpdf` and `_logpdf`). The three moves start
  at radii 1/2, 0 and 1/16 bohr. The expected log ratios are −1, −1.25
  and −0.65625. Closed forms, both directions and log fluxes use absolute
  tolerance 2e−13 and zero relative tolerance. The drift norm allows 2e−15
  for rounding.
* Omitting the proposal ratio gives an absolute log-flux error of 1 for
  the first pair. The same balance assertion must fail for that rule.
  At U = 0.25 it rejects the move that MALA accepts.
* For h = 0.25 and 0.5, use the two PCG64 streams from
  `SeedSequence(98).spawn(2)` in that order. Each starts 256 independent
  walkers with gamma radii and normalized isotropic Gaussian directions.
  Include all 512 post-step states per walker, requiring both acceptances
  and rejections. Each observable's standard error (SE) is the sample
  standard deviation of the independent walker time averages divided by
  16. This keeps serial correlation within each walker. SEs must be finite
  and positive. Both errors must lie within five SEs and within absolute
  limits of 0.05 bohr for the mean radius and 0.03 for the unit-ball
  probability. Estimates across variances must agree within five times
  the quadrature sum of their SEs.

Stationary starts test preservation of the law. They give no burn-in
estimate for displaced starts. This model covers only a single hydrogen
1s electron and makes no many-electron or device claim.
