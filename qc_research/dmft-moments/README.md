# Local Green function moments and Matsubara causality

Use `diagnose(omega, green)` to recover the first three matrix moments from
samples and locate the weakest causality margin. This CPU research example
uses NumPy and an orthonormal orbital basis. Run from the worktree root in Bash.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/dmft-moments/pin.py
bash qc_research/check.sh dmft-moments
```

The pin prints one JSON line with the model, versions, units, reference
arrays and absolute tolerances. Complex entries are `[real, imaginary]`.
To try the diagnostic on the same model, continue in that shell.

```bash
PYTHONPATH=qc_research:qc_research/dmft-moments "$py" -B - <<'PY'
import numpy as np
import pin
from fixtures.dmft.dmft import local_matrix
from moments import diagnose

z = pin.MU + 1j * pin.OMEGA
sigma = np.outer(pin.V, pin.V.conj()) / (z[:, None, None] - pin.EPSILON)
green, _ = local_matrix(z, pin.H, pin.WEIGHTS, sigma)
result = diagnose(pin.OMEGA, green)
print(result.moments)
print(result.reflection_error, result.min_eigenvalues.min(), result.worst_frequency)
PY
```

## Reading the diagnostics

Supply at least four distinct pairs of real, nonzero frequencies ±ω in eV,
in any order. Each requires a finite square matrix in eV⁻¹. Samples have
shape `(frequencies, orbitals, orbitals)` and use complex128. The caller
chooses the Matsubara grid and ensures the tail resolves the asymptotic regime.

Write R = (G + G†)/2 and J = (G − G†)/(2i). The result contains

- `spectral`, the Hermitian matrices −sgn(ω) J in input order, and
  `min_eigenvalues`, their smallest eigenvalues. A negative value beyond
  tolerance violates causality. `worst_frequency` gives the signed frequency
  of the smallest value, taking the first in case of a tie.
- `reflection_error`, the largest absolute entry of G(−iω) − G(iω)† over all pairs.
- `moments`, the three matrices Mᵣ in the expansion G = Σᵣ Mᵣ/(iω)ʳ⁺¹.
  Fit −ω J = M₀ − M₂/ω² + O(ω⁻⁴) and −ω² R = M₁ − M₃/ω² + O(ω⁻⁴)
  as cubics in x = (ωmin/ω)². The intercepts give M₀ and M₁.
  Multiplying the first slope at zero by −ωmin² gives M₂.

To separate the nodes on dense grids, take the sorted frequencies from
ωmax/3 through ωmax, extending down to the fourth largest if necessary.
Select both endpoints and the samples one third and two thirds of the way
through that index range, rounding indices down. The first node is ωmin.
For example, the odd frequencies through 511 eV give 171, 283, 397 and
511 eV. Check that all four nodes lie in the asymptotic regime for your model.

With V the cubic Vandermonde matrix, solve Vᵀ against the first two unit
vectors for the intercept and slope weights. Multiply the slope weights
by −ωmin² to get the weights b for M₂. Subtract the first sample of
Y = −ω J from all four before summing with b, since constants have zero slope.
A condition number above 1/√ε or an estimated roundoff contribution
ε ‖b‖₁ max|Y| above 10⁻⁸ eV² raises `ValueError`, with ε the float64 machine
precision. This checks amplification of input roundoff, without bounding
measurement noise or truncation error.

For F samples of size d, sorting costs O(F log F), the Hermitian eigenvalue
checks cost O(F d³), the fixed tail fit costs O(d²) and storage is O(F d²).

## Independent model check

The [fixture](../fixtures/dmft/dmft.py) normalizes k weights 1 and 3 and
averages inverses of zI − Hₖ − VV†/(z − ε), where z = μ + iω. Use its first
return value. The two physical orbitals couple to one auxiliary level.
All Hamiltonian entries, couplings and energies below are in eV.

```text
H₁ = [[0.75, 0.25i], [−0.25i, −0.25]]    H₂ = [[0, 0.25], [0.25, 0.5]]
V = (0.25, 0.125i)ᵀ                      ε = 0.75    μ = 0.25
β = π eV⁻¹    ω = ±(2n+1)π/β             n = 0, 1, 2, 15, 23, 31, 47
```

[The pin](pin.py) diagonalizes Aₖ = [[Hₖ,V],[V†,ε]] − μI once per k.
The Schur complement of the auxiliary block in iωI − Aₖ gives the fixture
inverse argument. For each eigenvalue E, let u be the physical part of its
normalized eigenvector. Sum the following terms over poles and k with
normalized weights pₖ. The pin converts real frequencies to float64 before
taking absolute values and squares so that integer grids give the same margins.

| Observable | Contribution | Absolute tolerance |
| --- | --- | --- |
| G | pₖ uu†/(iω − E) | 10⁻¹² eV⁻¹ |
| −sgn(ω) J | pₖ \|ω\| uu†/(ω² + E²) | 10⁻¹² eV⁻¹ |
| M₀ | pₖ uu† | 10⁻¹¹ |
| M₁ | pₖ E uu† | 10⁻¹⁰ eV |
| M₂ | pₖ E² uu† | 10⁻⁸ eV² |

Each spectral term is positive semidefinite and the pole expansion implies
reflection symmetry. Require reflection error ≤ 10⁻¹² eV⁻¹ and each minimum
eigenvalue ≥ −10⁻¹² eV⁻¹. Comparisons are entrywise with zero relative
tolerance and reject NaNs. The pin checks M₀ = I, M₁ = ⟨H − μI⟩ and
M₂ = ⟨(H − μI)²⟩ + VV† from the physical blocks of I, A and A² to 10⁻¹²
in each moment's units. This projection follows the spectral construction
in PySCF 2.15.1, `pyscf/agf2/aux_space.py`, functions `get_greens_function`
and `moment`. The pin explicitly centers both blocks and needs only NumPy.
For K momenta it uses O(K(d+1)³) work for diagonalization. It contracts
the physical rows with the pole factors in O((F+1)K(d+1)d²) work without
forming a separate orbital-pair matrix for every pole at every frequency.

The centered matrices have maximum absolute row sum ≤ 1 eV. For the
31, 47, 63 and 95 eV tail, the leading M₂ interpolation error is bounded
by (1 eV)⁸ times the sum of triple products of the four 1/ω² values,
below 3 × 10⁻¹⁰ eV². The tolerance allows for roundoff in the slope.

[The tests](test_moments.py) omit VV† from the expected M₂ to isolate a
moment failure. A separate control sets J at +1 eV to [[−1,2],[2,−1]] eV⁻¹,
keeps R and restores the negative partner by adjoint. Both diagonal entries
and the trace have the expected sign, yet −J has eigenvalue −1 eV⁻¹.
The tail stays unchanged. These checks cover sampled frequencies only.
Noisy data or a different pole scale may require different nodes and tolerances.
This model omits DMFT self-consistency, real-frequency continuation and materials predictions.
