# Diffusion Monte Carlo for a 1D harmonic oscillator

This offline CPU example separates the error of a finite imaginary-time step
from the effect of a finite walker population. It treats one particle with
ℏ = m = ω = 1. Energies are in ℏω and times in 1/ω. The model has no nodes,
electron interactions or spatial dimensions beyond one.

## Reproduce the check

Run from the checkout root with the research environment available.
The first command selects the same Python interpreter as the scoped runner.

```bash
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -B qc_research/r98-qmc-dmc-oscillator/pin.py
bash qc_research/check.sh r98-qmc-dmc-oscillator
```

For a single replica, pass the population, a NumPy seed sequence and the
discard and production lengths in **steps**. Counts accept Python and NumPy
integers, including unsigned values. The sampler converts h and a to Python
floats and squares real walker coordinates in float64. It returns the mean
mixed energies in the first and second halves of production.

```bash
PYTHONPATH=qc_research/r98-qmc-dmc-oscillator "$py" -B - <<'PY'
from numpy.random import SeedSequence
from dmc import Oscillator

early, late = Oscillator(h=0.08).run(512, SeedSequence(98), discard=100, steps=600)
print("mixed energy", (early + late) / 2)
PY
```

## Independent energies

For H = (−∂² + x²)/2, take A = (∂ + x)/√2. Then H = A†A + 1/2 gives a
lower bound of 1/2. The state ψ₀ ∝ exp(−x²/2) satisfies Aψ₀ = 0 and attains
it. In the Rayleigh quotient, both |ψ₀′|² and x²|ψ₀|² give x² exp(−x²)
up to normalization. The independent script uses SciPy 1.18.1
`scipy/special/_orthogonal.py`, `roots_hermite(8)`, to evaluate
Σ wᵢ xᵢ² / Σ wᵢ. The Gaussian weight is already included in wᵢ.

For ψT = exp(−a x²/2), b = 1 − a², the local energy is
E_L = HψT/ψT = (a + b x²)/2. The stationary mixed density ψTψ₀ has variance
1/(1 + a), giving mean energy 1/2. We use a = 0.5 to make selection matter.
The exact trial state a = 1 gives constant local energy and checks the estimator.

## One update and its finite-step reference

For f = ψTψ the imaginary-time equation has diffusion coefficient 1/2,
drift −ax and killing rate E_L − E_ref. A common reference energy cancels
when normalizing the weights. Initialize N independent walkers from ψT²
with variance 1/(2a). For each step h, the sampler performs three operations.

1. Weight old positions by exp(−h E_L), subtracting the largest log weight
   before exponentiation. Sample N parents independently with replacement
   from the normalized cumulative weights.
2. Propagate each offspring as x′ = (1 − ah)x_parent + √h Z with independent
   standard normal Z, including for siblings.
3. Average E_L(x′) with equal weights before the next selection. Reuse those
   energies in the next update. Keep only two running sums for production.

For 0 < a ≤ 1 and 0 < ah < 2 the Euler drift is stable. The sampler uses
O(N) memory and O(N log N) work per step for binary searches of the cumulative
weights. Production requires a positive even number of steps.

In the infinite-population limit a centered Gaussian remains Gaussian.
Selection adds bh to its precision, then drift and diffusion give

```text
V′ = h + (1 − ah)² V / (1 + bhV)
bV² + (2a − h)V − 1 = 0                  at stationarity
V = 2 / (2a − h + √((2a − h)² + 4b))
E_h = (a + bV) / 2
```

The independent script checks the variance update, mixed energy and
quadrature to absolute tolerance 1e−12 without importing the sampler.
At h = 0.4 and 0.08 the corresponding E_h values are 0.5582575694955840
and 0.5103060268852506. These pins depend on the order of selection and drift.

## Reading the regression

The grid uses children of `SeedSequence(98)` in (h, N) order (0.4, 4),
(0.4, 512), (0.08, 4), (0.08, 512). Each spawns 32 independent PCG64
replicas. Discard 8 time units and measure 48 per replica. For each cell
the reported SE is the sample standard deviation of replica means divided
by √32. Shared ancestry and time correlations make individual walkers and
steps unsuitable as independent samples. A late-minus-early mean beyond
three paired SE flags a possible transient.

The reported time bias is E_h − 0.5. The population residual is the sample
mean minus E_h and includes sampling noise. Their sum is the total signed
error. The regression requires all of the following.

- For N = 512, SE ≤ 0.003 and absolute population residual ≤ 0.012 at each
  step. The fine mean must lie within 0.025 of 0.5.
- At N = 512, the coarse-minus-fine difference must be within 0.015 of the
  pinned gap. At h = 0.08, the small-minus-large difference must exceed 0.02.
  Both differences must exceed three times the corresponding independent
  cell SE combined in quadrature.
- The fifth child supplies 32 replicas for a test-only uniform selection
  control at h = 0.08 and N = 512. With equal weights the marginal variance
  solves V = (1 − ah)²V + h, giving V = 1/(2a − a²h). The control mean must
  be within 0.025 of 0.6326530612244898 and fail the same fine-energy check.

The small population deliberately exposes population bias. These checks
measure two finite steps and two population sizes. They do not establish
a convergence rate or rule out smaller transients.
