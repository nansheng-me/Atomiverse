# Inverse Weiss field for a matrix self-energy

Run the CPU regression from the worktree root.

```bash
bash qc_research/check.sh dmft-weiss
```

The runner discovers [five checks](test_weiss.py) using the research Python
environment. In the runner's working directory, import
`local_matrix` from `fixtures.dmft.dmft` and call
`g, w = local_matrix(z, hk, weights, sigma)`. Both results have shape
(frequency, orbital, orbital). The [fixture](../fixtures/dmft/dmft.py)
checks Hermitian Hamiltonians, normalizes the weights and computes

```text
G(z) = sum_k w_k [z I − H_k − Σ(z)]⁻¹      (eV⁻¹)
W(z) = G(z)⁻¹ + Σ(z)                      (eV).
```

Invert after averaging. The second result is the inverse Weiss field
𝒢₀⁻¹. The hybridization Δ enters through W = z I − A − Δ.

## Model and independent reference

Use two orthonormal orbitals, raw weights (1, 3) and the complex matrices
H₁, H₂ and V in [the pin script](pin_weiss.py), all in eV.
Set μ = 0.2 eV, β = 12 eV⁻¹ and z = μ + i(2n+1)π/β for n = 0, 1, 3, 7.
The test builds a causal self-energy from the columns vₐ of V and the
levels of E = diag(−0.7, 0.9) eV, using Σ(z) = Σₐ vₐ vₐ† / (z − Eₐ).

For the reference, take p = 1/4 and q = 3/4. Rotate the momentum basis
to (√p, √q) and (√q, −√p). The first diagonal block of the rotated
resolvent is G. The common self-energy stays diagonal in momentum space.
The rotated Hamiltonian has diagonal blocks A = pH₁ + qH₂ and
B = qH₁ + pH₂, with coupling T = √(pq)(H₁ − H₂). Eliminating the
second block by a Schur complement gives

```text
G⁻¹ = z I − A − Σ − T [z I − B − Σ]⁻¹ T†.
```

Eliminate the pole levels in the Hermitian cavity below to recover the
same bracketed resolvent in its upper block. This lets the reference
evaluate W directly from eigenpairs, without computing G or inverting it.

```text
C = [ B   V ] = U diag(λ) U†
    [ V†  E ]
D = T U[:m, :]
Δᵢⱼ(z) = Σₐ Dᵢₐ D*ⱼₐ / (z − λₐ)
W(z) = z I − A − Δ(z)
```

For m orbitals, r poles and f frequencies, one Hermitian diagonalization
and the projected sums cost O((m+r)³ + f m²(m+r)). The test compares
every entry of both a fresh spectral sum and the CPU result to the
[stored pin](weiss_pin.json). Complex values use [real, imaginary] pairs.
To regenerate the pin from the independent calculation alone, run

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/dmft-weiss/pin_weiss.py > qc_research/dmft-weiss/weiss_pin.json
```

## What the regression detects

The absolute tolerance is 10⁻¹² eV for W and 10⁻¹² for both
G(W − Σ) = I and (W − Σ)G = I, with zero relative tolerance. These
bounds allow double-precision roundoff for this small positive-frequency
model. At the first frequency each [Hₖ, Σ] must exceed 10⁻⁶ eV² and
[G, Σ] must exceed 10⁻⁶ in maximum entry magnitude.

The correct left solve is G W = I + G Σ. The control solves
G W_bad = I + Σ G. It must produce a finite matrix of the same shape,
miss the pin by more than 10⁻⁶ eV and fail the same entrywise assertion.
A failed solve cannot pass this control.

This CPU example checks one bath update in the full correlated space.
It covers neither impurity self-consistency nor a material calculation,
real-frequency continuation or a device backend.
