# Half-cell Coulomb truncation for a neutral slab

This CPU regression measures electrostatic energy per area for two plane-uniform
Gaussian sheets. It tests the boundary condition used in slab screening. It
covers only the planar average at zero in-plane momentum. It makes no prediction
for a material, a GW self-energy or a quasiparticle gap.

## Run offline from the repository root

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research "$py" -B -Werror qc_research/gw-slab/pin.py
bash qc_research/check.sh gw-slab
```

The pin prints one JSON line per geometry with the isolated field integral,
its analytic value and the independent finite-cell energy, all in Ha/bohr².
The tests use NumPy and SciPy. The numeric pins in the tests come from this
command with SciPy 1.18.1 and the [slab fixture](../fixtures/slab/slab.py)
at revision `204de87039f527fc66d8b15243c3b4f5a91bc77c`.

## Model and CPU calculation

Sheets of charge ±σ (e/bohr²) have centers ±d/2 and standard deviation s.
All lengths are in bohr. Increase the total cell height L at fixed d, s, σ
and fixed physical cutoff Gmax. The fixture's `reciprocal(L, d, width, sigma,
cutoff, truncate=True)` pairs positive and negative modes of its `kernel`.
For Gₙ = 2πn/L, integration of 2π exp(−q|z|)/q over |z| ≤ L/2 gives

    v(q,n) = 4π [1 − (−1)ⁿ exp(−qL/2)] / (q² + Gₙ²)
    |ρₙ|² = 4σ² sin²(Gₙd/2) exp(−s²Gₙ²)
    U(L) = Σₙ₌₁ᴺ v(0,n) |ρₙ|² / L,    N = floor(Gmax L / 2π).

At q = 0 odd modes have weight 8π/Gₙ² and nonzero even modes vanish.
Only exact neutrality permits omission of the divergent origin. The Fourier
sum takes O(N) terms.

## Independent references and failure control

The neutral planar Green function is −2π|z| up to a constant. Repeating
its centered half-cell restriction replaces |z| by D(z) = |remainder(z,L)|.
The constant cancels between the two self and two cross terms. The energy
factor 1/2 leaves one of each. The difference of two independent Gaussian
positions has standard deviation √2 s, so for standard normal t and X = √2 s t,

    U_L = 2πσ² E[D(X + d) − D(X)].

[The pin](pin.py) reduces the pair integral to one quadrature with work
linear in the number of integrand evaluations. It splits at every cusp
X or X + d = kL/2 inside −12 < t < 12. SciPy's `quad` uses absolute and
relative tolerances of 1e−13 before scaling. Integration warnings, nonfinite
results or a scaled error estimate plus tail bound πσ²L Pr(|t| > 12) above
2e−15 Ha/bohr² fail the pin.

For isolated sheets the fixture's `real_energy` integrates E²/(8π) over the
full line by symmetry. Gauss's law and `closed_form` give

    E(z) = 2πσ [erf((z + d/2)/(√2 s)) − erf((z − d/2)/(√2 s))]
    U∞ = 2πσ² [d erf(d/(2s)) + (2s/√π) expm1(−d²/(4s²))].

All energy comparisons use an absolute tolerance of 2e−15 Ha/bohr² and
zero relative tolerance. For (d, s, σ) = (4, 0.5, 0.01) use L = 12, 16, 20,
24, 32, 48, 64 and 96. Both cutoffs (20 and 24 bohr⁻¹) must agree with
each other and U_L. At L = 12 the error from U∞ exceeds 1e−8 Ha/bohr²
because the Gaussian tails extend beyond the half-cell separation. It
decreases through L = 16 and 20 and stays within tolerance from 20 onward.
Repeat the plateau check for (3, 0.35, 0.04) from L = 24 onward.

On both plateaus, `truncate=False` uses 4π/Gₙ². Enforcing zero mean field
removes the uniform dipole field 4πσd/L. With negligible image overlap,
U∞ − U₃ᴅ = 2π(σd)²/L. Each control must be finite, fail the same plateau
assertion and reproduce this signed deficit.
