# Where the longitudinal first moment goes

On this eight-site ring, keeping excitations through 1.5 J₁ leaves positive
spectral weight at both momenta below, yet misses a substantial part of the
energy-weighted sum. Each row uses the original peak weights.

| q | Full M₁ / J₁ | Retained M₁ / J₁ | Lost M₁ / J₁ | Lost M₀ |
|---|---:|---:|---:|---:|
| 3π/4 | 0.480290987126 | 0.354338893928 | 0.125952093198 | 0.060835883910 |
| π | 0.600985827496 | 0.289197253884 | 0.311788573612 | 0.151513603044 |

## Run on CPU

From the research checkout root, use Bash and the installed NumPy and SciPy
environment selected by the scoped runner.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
dir=qc_research/r98-mag-spectral-moment
"$py" -B "$dir/pin.py"
PYTHONPATH="$dir" "$py" -B - <<'PY'
from spectral_moment import solve
r = solve()
print(r.ground_energy)
for m in (3, 4):
    print(m, r.full[m], r.retained[m], r.discarded[m])
PY
bash qc_research/check.sh r98-mag-spectral-moment
```

The independent pin emits one JSON record. Each band from `solve()` has
eight rows ordered by momentum index m and two columns (M₀, M₁). M₀ is
dimensionless. Energies and M₁ are in J₁ units.

## Model and calculation

Take N = 8 labeled spin-½ sites at zero temperature, ℏ = 1, J₁ = 1 and
J₂ = 0.30. For each site i = 0,…,7, count the forward bonds of length
r = 1, 2 once, with site indices modulo N.

```text
H = Σᵢ Σᵣ Jᵣ Sᵢ · Sᵢ₊ᵣ
q = 2πm/N                  Fq = Σⱼ exp(−iqj) Szⱼ / √N
Δₙ = Eₙ − E₀              wₙ = |⟨n|Fq|0⟩|²
Szz(q,ω) = Σₙ wₙ δ(ω−Δₙ)   M₀ = Σₙ wₙ       M₁ = Σₙ Δₙ wₙ
```

Each delta has unit area. Both H and Fq conserve total Sz. The sector
solver enumerates the B = 70 four-up bit strings. A bond contributes
Jᵣ szᵢ szⱼ on the diagonal and Jᵣ/2 between opposite-spin configurations
related by exchanging that pair. One SciPy `linalg.eigh` gives all
eigenvectors V. Projecting the eight columns Fq|0⟩ with Vᵀ gives every
transition amplitude. Sum the squared moduli over all states and separately
over Δ ≤ 1.5 and Δ > 1.5, without renormalizing. Dense diagonalization costs
O(B³) work and O(B²) memory, with O(N B²) work for the projections.

## Independent check and limits

The pin constructs H directly with NumPy `kron` products of Pauli matrices
divided by two and identities, and builds each Sz diagonal independently.
It checks reality and symmetry before NumPy `linalg.eigh` on all 256 states.
The unique ground energy −3.213724921398 J₁ agrees with the sector result,
so the sector contains the ground state and all longitudinal transitions.
The gap is 0.362415 J₁. The nearest level to the cutoff is 0.106079 J₁
away, keeping degenerate levels together.

For diagonal entries f of Fq and ground vector g, the pin evaluates

```text
Cq = ½ ⟨g|[Fq†,[H,Fq]]|g⟩ = −½ Σₐᵦ gₐ* Hₐᵦ |fₐ−fᵦ|² gᵦ.
```

Inserting complete eigenstates gives Cq = (M₁(q) + M₁(−q))/2. A real
ground state and F−q = Fq* make the two moments equal. The pin checks
this directly using u†(H−E₀)u for u = Fq g. For each side of the cutoff
it projects u onto the span of all corresponding eigenstates and evaluates
the projected norm squared and energy form. For D = 2ᴺ = 256 states,
the dense solve costs O(D³) work and O(D²) memory.

Tests use zero relative tolerance and absolute tolerance 10⁻¹¹ in the
units of each observable. They check inversion, M₁(0) = 0, Σq M₀ = N/4
from (Sz)² = 1/4, and closure of both bands. The truncated 3π/4 result
must fail the same full-moment assertion. The losses above are systematic
cutoff errors, far above roundoff. There is no sampling uncertainty.
These finite-ring values give no thermodynamic-limit estimate.
