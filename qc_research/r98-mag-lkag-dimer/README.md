# LKAG curvature of a frozen spin dimer

This CPU research example computes the energy cost of rotating one local
field through a small angle. For a fixed count of occupied spinors N,

    K = d²E_N(0, θ)/dθ² at θ = 0, in eV/rad².

A positive K means the parallel state is locally stable against this
rotation. The equal-site example changes sign when the second electron
occupies the upper spin-up level.

## Run from the worktree root

Use the offline Python environment selected by the research runner.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
item=qc_research/r98-mag-lkag-dimer
PYTHONPATH="$item" "$py" -B -c 'from lkag import curvatures; print(curvatures(0, 0, 2, 2, 1))'
"$py" -B "$item/pin.py"
bash qc_research/check.sh r98-mag-lkag-dimer
```

`curvatures(eps1, eps2, b1, b2, t, fillings=(1, 2))` returns one value per
requested filling, in input order. Supply real energies in eV and a nonempty
sequence of integer counts chosen from 1 and 2. You can mix Python and
NumPy integers. With `import numpy as np`, `fillings=(np.uint64(2), 1)`
requests the two-electron result first, then the one-electron result.
Floats and booleans raise `ValueError`. The dense pin checks both fillings
together. Each calculation raises `ValueError` for a requested Fermi gap
at or below eight times float64 machine epsilon times the largest absolute
eigenvalue in its spectrum or stencil. Both paths convert scalar inputs to
float64 before arithmetic. For example, with equal site energies of 1 eV
and b = t = float32(0.1) eV, the middle levels coincide at 1 eV. The
two-electron gap closes while the one-electron curvature remains b/8.

## Model and sign convention

There is one orbital per site, real hopping −tI and a frozen on-site block

    Hᵢ = εᵢ I − bᵢ (σz cos θᵢ + σx sin θᵢ).

The full spin splitting is 2bᵢ. Electrons are noninteracting, with no
spin–orbit coupling, self-consistency or thermal smearing. Each of the
lowest N spinors contributes its eigenvalue once to the band energy.
This follows the unit-occupation convention of `pyscf/scf/ghf.py`,
`get_occ` (lines 150–178). The model uses unrounded levels directly and
requires no molecular calculation. K refers only to this frozen model.

At θ₁ = θ₂ = 0 the two spin blocks have diagonal entries εᵢ ∓ bᵢ.
For each spin σ let U contain the eigenvectors as columns. The intersite
Green function and the occupied residues of G↑₁₂ G↓₂₁ are

    Pσᵢⱼ,m = Uσᵢₘ Uσⱼₘ*
    Gσᵢⱼ(z) = Σₘ Pσᵢⱼ,m / (z − eσₘ)
    S = Σₘₙ Re(P↑₁₂,m P↓₂₁,n) (f↑ₘ − f↓ₙ) / (e↑ₘ − e↓ₙ).

Filling the combined spectrum gives f = 0 or 1. Equal occupations cancel
before division, including coincident poles. The derivative at site i
inserts −bᵢσx there. In second-order perturbation theory the two conjugate
terms give ∂₁∂₂E = 2b₁b₂S. A common rotation leaves the energy unchanged,
so E depends only on θ₂ − θ₁ and **K = −2b₁b₂S**. This fixes the sign and
factor of two independently of any Heisenberg pair-counting convention.

The CPU path uses two 2×2 eigensystems, two intersite projector vectors
and four pole pairs per filling. Exact residues avoid quadrature and
broadening. The independent pin builds five real 4×4 matrices per step in
site-major order (1↑, 1↓, 2↑, 2↓). It sums the lowest N levels at angles
(−2h, −h, 0, h, 2h), subtracts E_N(0), then applies weights
(−1, 16, −30, 16, −1)/(12h²). Both paths reuse the spectra for both
fillings. Each dense diagonalization costs cubic work and quadratic
storage in its matrix dimension. NumPy 2.6.0 provides the stacked solves
in `numpy/linalg/_linalg.py` via `eigh` (line 1488, projectors) and
`eigvalsh` (line 1245, energies only).

## Checks

For ε₁ = ε₂ = 0 and b₁ = b₂ = b > t > 0, the levels are
±√(b² + t² ± 2bt cos(θ/2)). Differentiating the occupied sum gives
K₁ = bt/[4(b+t)] and K₂ = K₁ − bt/[4(b−t)]. For (ε₁, ε₂, b₁, b₂, t)
= (0, 0, 2, 2, 1) eV these are 1/6 and −1/3. The asymmetric input
(0.15, −0.2, 0.5, 0.35, 0.8) eV occupies both spin channels at N = 2.

| Sites | N | Residues K | Dense K at h = 0.01 rad | Minimum gap over both stencils (eV) |
| --- | ---: | ---: | ---: | ---: |
| Equal | 1 | 0.166666666667 | 0.166666666654 | 1.999467 |
| Equal | 2 | −0.333333333333 | −0.333333332613 | 2.000000 |
| Asymmetric | 1 | 0.068078018442 | 0.068078018440 | 0.817854 |
| Asymmetric | 2 | −0.137546686103 | −0.137546685792 | 0.794379 |

All curvature tolerances are absolute in eV/rad², with zero relative
tolerance. Tests require agreement within 1e−12 for the exact fractions
and 2e−9 for the fine dense stencil. Halving the prefactor must fail that
same comparison for every row. Every sampled gap must exceed 0.75 eV,
and changing h from 0.02 to 0.01 rad must change K by at most 2e−8.
Stochastic sampling error is zero. The dense estimate carries O(h⁴)
truncation and O(machine epsilon × energy scale / h²) roundoff.
