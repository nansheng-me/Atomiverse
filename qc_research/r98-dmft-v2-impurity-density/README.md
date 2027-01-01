# One-bath Anderson impurity density

This CPU research example returns the total impurity occupation `n` and
double occupancy `D` as dimensionless floats. It treats one interacting
orbital and one spin-degenerate bath orbital at fixed chemical potential
μ = 0. The bath is prescribed. There is no DMFT self-consistency loop.

From the checkout root, use the scoped Python environment with NumPy and SciPy.

```bash
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
slug=r98-dmft-v2-impurity-density
PYTHONPATH="qc_research/$slug" "$py" -B -c \
  'from density import impurity_density; print(impurity_density(3, 2, 0.7, 0.45))'
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
```

The example gives approximately `(1.005531383777, 0.068912846529)`.
Pass finite real scalars to `impurity_density(beta, u, epsilon_b, v)`.
The inverse temperature β must be positive in eV⁻¹. The interaction U,
bath energy εᵦ and hopping V are in eV.

## Thermal trace

With impurity operators d, bath operators b, impurity number N = n↑ + n↓,
pair projector P = n↑ n↓ and total bath number Nᵦ, the Hamiltonian is

```text
H = εᵦ Nᵦ + V Σσ (d†σ bσ + b†σ dσ) + U (P − N/2 + 1/4) + λ N.
```

The source λ (eV) is zero for measurements. In each spin factor the basis
is (empty, d, b, db), with impurity mask (0, 1, 0, 1) and bath mask
(0, 0, 1, 1). Each hopping term contains two fermion operators, so signs
from the other spin cancel. The Kronecker sum of the two one-spin blocks
plus the diagonal interaction spans all 16 states.

[density.py](density.py) subtracts min(0, εᵦ) per spin from the bath and
−|U|/4 from the interaction before adding their diagonals. This preserves
small interaction splittings for a filled bath and keeps the common
interaction energy out of weak-hopping energy differences at large β.
NumPy `linalg/_linalg.py` (`eigh`) supplies orthonormal eigenvectors qᵢ.
At low temperatures, a small rotation between nearly degenerate states
can change the occupations even when their energies are accurate. We split
the sorted spectrum at its largest adjacent gap and collect the vectors
below it in Q. Diagonalizing Qᵀ(HQ) gives a rotation R. Replacing Q by QR
resolves the mixing on the smaller energy scale of this block. All states
on both sides of the gap still enter the trace.

We then evaluate Eᵢ = qᵢᵀ H qᵢ in the shifted basis. The Rayleigh quotient is
stationary at an eigenvector, so small errors in its direction affect the
energy only to second order. This helps resolve shifts of order V²/|εᵦ|
for weak hopping before multiplication by a large β.

Normalize wᵢ = exp[−β(Eᵢ − min E)] over all particle sectors. All energy
shifts cancel in the normalization. The probability of basis state a is
Σᵢ |qₐᵢ|² wᵢ / Σᵢ wᵢ, the diagonal of the normalized thermal density matrix.
Contracting it with the sum and product of the impurity masks gives n and D.
The float64 trace takes O(m³) work and O(m²) storage for m = 16.

## Independent checks

[pin.py](pin.py) emits JSON for four cases. It constructs fermionic
operators in bit order (d↑, d↓, b↑, b↓), with one sign flip per occupied
lower bit. It shares no Hamiltonian or eigenvectors with the CPU trace.

- **Occupied poles.** NumPy `eigh` gives levels E and eigenvectors Q.
  Normalize pᵢ ∝ exp[−β(Eᵢ − E₀)] over all states. For each spin let
  A = Qᵀ dσ Q and B = Qᵀ (n_opposite dσ) Q. With Δᵢⱼ = Eⱼ − Eᵢ, detailed
  balance gives Wᵢⱼ = (pᵢ + pⱼ) expit(−βΔᵢⱼ) = pⱼ. Sum W |A|² for each
  spin's density and W A B for each independent estimate of D. The
  amplitudes are real and completeness gives d†σ n_opposite dσ = P.
  The spin-up sum of (pᵢ + pⱼ)|Aᵢⱼ|²/(iω − Δᵢⱼ) checks the first three
  positive frequencies ω = (2k+1)π/β against
  [anderson_ed](../fixtures/dmft/dmft.py#L75-L104). The fixture supplies
  G only. No frequency cutoff enters either occupation.
- **Free energy.** Recompute F = −logsumexp(−β eigvalsh(H))/β using
  SciPy `special/_logsumexp.py` and eigenvalues alone. Cyclicity of the
  thermal trace gives n = ∂λF and D = ∂UF + n/2 − 1/4, using the
  derivative value of n. Hold β, εᵦ and V fixed. Apply
  [F(x−2h) − 8F(x−h) + 8F(x+h) − F(x+2h)]/(12h) to each parameter
  at h = 0.001 and 0.0005 eV. Both spacings must pass separately.

[test_density.py](test_density.py) uses absolute tolerances with zero
relative tolerance. The trace must agree with each spin's D and the
spin-summed n within 2e−12, and with the free-energy results within 1e−8.
The G tolerance is 2e−12 eV⁻¹. The analytic checks use 2e−12. At V = 0,
n = 1 and D = 1/[2(1 + exp(βU/2))]. At U = 0, projecting the two
one-body Fermi occupations onto d gives n/2 and the spins factorize.
At β = 10⁶ eV⁻¹ the checks vary the decoupled bath level at U = 2×10⁻⁶ eV
and test weak hopping V = 0.003 eV at εᵦ = ±10 eV for U = 0.
At the same β with εᵦ = 0 and V = 0.001 eV, particle-hole symmetry gives
n = 1 for U = −10 eV. Transforming just the down spin reverses U and maps
P to n↑ − P, so D(−10 eV) + D(10 eV) = 1/2.

For the cold attractive case, `pin.cold_reference` checks εᵦ = ±10⁻⁸ eV
at the same β and V against a direct thermal trace. It builds H from
occupation bits in order (d↑, b↑, d↓, b↓) and evaluates exp(−βH/2²⁶)
through Taylor order 40 at both 50 and 75 decimal digits. The scaled
matrix has infinity norm below 0.04. Each of 26 squarings divides the
result by its trace, preserving the final normalized density matrix.
Both n and D must agree with the pins within 2e−12 for each bath sign.

The tests check max(0, n−1) ≤ D ≤ n/2 and reject both factorization
in the interacting atom and use of the raw shifted U derivative as D.
