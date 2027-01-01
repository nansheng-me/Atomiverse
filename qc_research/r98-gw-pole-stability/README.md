# GW self-energy near coincident poles

This CPU research example checks which spectral weights can be recovered from
real, unbroadened samples of the diagonal correlation self-energy for orbital
0. It assumes **known pole locations** in a finite three-orbital model.
It does not locate unknown poles, solve for quasiparticle energies or test
noisy analytic continuation.

From the checkout root in the offline environment, run

```bash
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-gw-pole-stability/pin.py
bash qc_research/check.sh r98-gw-pole-stability
```

The first command after interpreter selection prints JSON in decreasing
half-splitting order. Each case gives the occupied cluster first, then the
virtual cluster. Within each cluster, residues follow ascending pole energy.
The runner checks regeneration in a separate process and tests all three cases.
The pin uses only the Python standard library. The runner needs NumPy and SciPy.

## Analytic reference

Use Hartree atomic units, one doubly occupied orbital and energies
(−1/2, 1/2, 1/2). For h = 2⁻¹⁸, 2⁻⁴⁰ and 0 Ha, set Ω± = 3/2 ± h,
a = (Ω−² − 1)/4 and b = (Ω+² − 1)/4. Start with an identity Coulomb
metric in pair order (00, 01, 02, 11, 12, 22). Couple 00 symmetrically
to (01, 02) by (1/8, −1/4) and replace the transition block by
K = [[a+b, a−b], [a−b, a+b]] / 2. The test checks positive definiteness
and expands the metric into real chemists' integrals.

The unit gap gives the direct RPA matrix I + 4K. Its normalized symmetric
and antisymmetric modes have frequencies Ω− and Ω+, respectively. Squaring
the projections of the 00 couplings gives 1/128 and 9/128. The two virtual
channels contribute the squared norm of K acting on each mode, a² or b².
Multiplying by the spin and normalization factor 2/Ω gives

| Cluster | Poles in mode order (Ha) | Residues in mode order (Ha²) |
| --- | --- | --- |
| Occupied | −1/2 − Ω−, −1/2 − Ω+ | 1/(64Ω−), 9/(64Ω+) |
| Virtual | 1/2 + Ω−, 1/2 + Ω+ | 2a²/Ω−, 2b²/Ω+ |

[The pin](pin.py) uses Python 3.12 `fractions.Fraction` to sum residues at
equal energies and compute each cluster's Mₖ = Σⱼ Rⱼ Pⱼᵏ for k = 0, 1, 2.
Only the JSON output rounds to binary64. At h = 0 the two distinct poles
have total residues 5/48 and 25/96 Ha². Individual mode weights then depend
on the eigenbasis.

## Reconstruction and checks

[The test](test_pole_stability.py) calls the [GW fixture](../fixtures/gw/gw.py)
`modes` and `poles` functions once per model. It calls `correlation` with that table for every
sample of Σc(w) = Σⱼ Rⱼ/(w − Pⱼ). The denominator signs agree with PySCF
2.15.1 `pyscf/gw/gw_exact.py` (`kernel` and `get_sigma_element` at η = 0).
PySCF is unnecessary for this test. [Dyson roots](../fixtures/gw/dyson.py)
carry Green's function weights, which describe a different observable.

For each center c = ±2 Ha use r = 1/8 Ha and sample w = c + r × {−2, −1, 1, 2}.
With t = (w − c)/r, combining the two denominators gives the cluster's
contribution to rΣc as

```text
(A t + B) / (t² − (h/r)²)
A = Rlow + Rhigh                  B = h (Rhigh − Rlow) / r
M₀ = A                            M₁ = c A + r B
M₂ = (c² + h²) A + 2 c r B
```

The fit takes only frequencies, self-energy samples and support. These paired
columns stay independent as h vanishes. A single NumPy `linalg.lstsq` solve
fits the two clusters jointly. For n samples and four columns the dense SVD
costs O(n × 4²) work and the design matrix stores 4n entries.

All numerical comparisons use zero relative tolerance. Require full rank,
condition number below 5 and a maximum scaled residual below 2 × 10⁻¹⁴ Ha².
Five held-out frequencies check the same scaled accuracy. With unit-scale
inputs and this conditioning, 2 × 10⁻¹⁴ allows for binary64 roundoff in
the poles (Ha) and each cluster moment (Haᵏ⁺²). At h = 0, B must vanish
within 2 × 10⁻¹⁴ Ha².

Only at h = 2⁻¹⁸ Ha do we recover (A ∓ rB/h)/2. The factor r/h = 32768
amplifies rounding, so the nonnegative residues have a 5 × 10⁻¹¹ Ha²
absolute tolerance. At 2⁻⁴⁰ Ha the amplification reaches 2³⁷. We check
moments without this division. Swapping occupied weights at fixed energies
preserves M₀ but changes M₁ by magnitude 2h |Rhigh − Rlow|, detectable even
at the smaller nonzero splitting. At coincidence every moment is unchanged.
