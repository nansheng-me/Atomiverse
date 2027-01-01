# Orbital gauge invariance in a complete active space

This CPU research check asks whether rotating all active orbitals preserves
the ground state, its electronic energy E and its interaction energy W.
The wavefunction coefficients and densities change basis. Comparing their
entries directly would give a spurious discrepancy.

Run from the checkout root with the research interpreter and PySCF installed.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-cas-v2-orbital-gauge
bash qc_research/check.sh "$slug"
"$py" -B "qc_research/$slug/pin.py"
```

The pin exits on disagreement. On success it prints one JSON line with the
PySCF version and two cases in table order. Compare each `site` result with
`identity` and `rotated`. All energies are in Hartree with zero core offset.

| Active space | Site energies ε | Hoppings t | Repulsions U | E | W |
| --- | --- | --- | --- | ---: | ---: |
| CAS(2,2) | 0, 0 | 1 | 3, 3 | −1 | 0.6 |
| CAS(4,4) | −0.30, 0.10, 0.25, −0.05 | 0.80, 0.55, 0.70 | 1.60, 2.00, 1.30, 1.90 | −1.93868624729614 | 0.941297001011317 |

## Independent site calculation

Each open Hubbard chain has N = m electrons on m sites, half of each spin.
For one spin, list the bit strings I with m/2 occupied sites in ascending
integer order. The occupation vector n(I) gives the diagonal K(I,I) = n(I)·ε.
A hop across bond i changes precisely the bits in `3 << i`. It crosses no
occupied orbital of that spin, so K(I,J) = −tᵢ for that XOR and zero for all
other off-diagonal pairs. The kinetic matrix uses floating point even for
integer ε. The dimer regression checks that both `(0, 0)` and `(0.0, 0.0)`
retain the off-diagonal element −0.5 Ha for t = 0.5 Ha.

With alpha rows and beta columns, V(I,J) = ∑ᵢ Uᵢ nᵢ(I) nᵢ(J). Flatten with
beta fastest. The CPU function `site_solution(chain)` uses NumPy to diagonalize

    H = K ⊗ 1 + 1 ⊗ K + diag(vec V)
    W = ∑_{I,J} V(I,J) |C(I,J)|²

where C is the normalized lowest eigenvector. The dimer singlet block
`[[0, −2t], [−2t, U]]` gives E = (U − √(U² + 16t²))/2. Differentiating
with respect to the common U gives W = U ∂E/∂U. The triplet lies at zero.

## Rotated calculation and controls

The independent PySCF input has hᵢᵢ = εᵢ, symmetric nearest-neighbor entries
−tᵢ and only gᵢᵢᵢᵢ = Uᵢ in chemist notation. Start with R = 1. Right-multiply
the block `[[cos θ, −sin θ], [sin θ, cos θ]]` on ordered zero-based columns
(0,1) at 0.37 radians. For four sites continue with (1,2,−0.53),
(2,3,0.29), (3,0,−0.41). Solve afresh in each gauge using h′ = RᵀhR
and g′ with R applied to all four indices. Request two roots in the full
fixed-population space. The gap must exceed 10⁻⁶ Ha. Check ⟨S²⟩ = 0 on
the lower root because zero spin projection alone also admits triplets.

For the spin-summed, normal-ordered densities use

    γ(p,q) = ∑σ ⟨a†(qσ) a(pσ)⟩
    Γ(p,q,r,s) = ∑στ ⟨a†(pσ) a†(rτ) a(sτ) a(qσ)⟩
    W′ = ½ ∑pqrs g′(p,q,r,s) Γ′(p,q,r,s)
    E′ = ∑pq h′(p,q) γ′(q,p) + W′

Check both full density tensors after rotation, tr γ = N and
∑ᵣ Γ(p,q,r,r) = (N−1) γ(q,p). Pairing Γ′ with unrotated g must change W
by more than 10⁻³ Ha in each rotated case. The resulting `wrong_g_error_ha`
is about 1.091194 and 0.693633 Ha respectively.

Antisymmetry gives the overlap of two spin determinants as the minor
L(I,J) = det R[I,J] on their occupied sites. Thus C′ = Lᵀ C L.
Apply the inverse lift using Rᵀ and check unit absolute overlap,
the Euclidean residual ‖H C_back − E′ C_back‖ and W from the site
probabilities. This last check is independent of the pair density.

All equality tests use zero relative tolerance and absolute tolerance
10⁻¹¹ in Ha for energies and residuals, ℏ² for spin squared and unitless
for the remaining identities. The four-site values come from the PySCF
2.15.1 identity solve in `pin.py` and agree with the site diagonalization.
The relevant PySCF routines are `ao2mo/incore.py` (`full`, `general`),
`fci/direct_spin1.py` (`kernel`, `kernel_ms1`, `make_rdm12`),
`fci/spin_op.py` (`spin_square0`) and `fci/addons.py`
(`transform_ci_for_orbital_rotation`, `transform_ci`).

## Limits and cost

The two-gauge checks cover only the two real, half-filled chains above.
There is no orbital optimization, frozen core, complex rotation or device execution.
With D = binomial(m,m/2)² determinants (4 and 36), dense diagonalization costs
O(D³) work and O(D²) storage. Transforming a rank-four tensor one index at a
time costs O(m⁵) work and O(m⁴) storage. The equal-spin lift reuses one
matrix of minors and multiplies on both sides of C without forming L ⊗ L.
