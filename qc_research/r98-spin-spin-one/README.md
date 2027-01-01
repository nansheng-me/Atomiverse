# Edge states in the spin-1 AKLT chain

This CPU research example diagonalizes the Affleck–Kennedy–Lieb–Tasaki
(AKLT) parent Hamiltonian for open and periodic boundaries. It uses
ℏ = 1 and gives a bond in total spin 2 one unit of energy.

Run from the checkout root with the local research environment active.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
d=qc_research/r98-spin-spin-one
PYTHONPATH="$d" "$py" -B - <<'PY'
import numpy as np
from aklt import spectra

for boundary, sectors in spectra(6).items():
    levels = np.sort(np.concatenate(list(sectors.values())))
    k = np.count_nonzero(abs(levels) <= 1e-11)
    print(boundary, k, levels[k] - levels[0])
PY
"$py" -B "$d/pin.py"
bash qc_research/check.sh r98-spin-spin-one
```

At six sites expect four open zero modes and a gap of about 0.39845123
above them. Closing the chain leaves one zero mode and a gap of about
0.34786573. The gaps use zero-based indices, respectively E₄ − E₀ and
E₁ − E₀. The open E₁ − E₀ vanishes within roundoff.

## Sector calculation

For integer N ≥ 3, `aklt.spectra(N)` returns a dictionary keyed by
`open` and `periodic`. Each value maps every total magnetization M from
−N to N to a sorted array of energies including multiplicities.
Both solvers convert integer site counts to Python integers before
computing dimensions and sector bounds. For example, `spectra(np.uint8(5))`
returns all 243 levels per boundary across sectors −5 through 5.

In the basis m = (1, 0, −1), Sᶻ is diagonal and S⁺ has √2 on the first
superdiagonal, with S⁻ its transpose. On one bond,

```text
X = Sᶻ ⊗ Sᶻ + (S⁺ ⊗ S⁻ + S⁻ ⊗ S⁺) / 2
h = (X² + 3X + 2I) / 6
```

Adding two spin-1 moments gives X = [J(J+1) − 4]/2, hence eigenvalues
−2, −1 and 1 for J = 0, 1 and 2. The polynomial evaluates to 0, 0 and 1.
We square X locally and sum h over the N−1 neighboring pairs.
The ring adds the bond (N−1, 0) once.

A product state has integer index Σᵢ (1 − mᵢ) 3ⁱ. Each nonzero matrix
element of h preserves M = Σᵢ mᵢ. Grouping columns by their two local
digits lets us update both digits by adding their changes times the
corresponding powers of three. We check each real block for symmetry
before solving it with NumPy 2.6.0 `numpy.linalg.eigvalsh`
(`numpy/linalg/_linalg.py`). For D = 3ᴺ and sector dimensions dₘ, this
uses O(ND + maxₘ dₘ²) memory. Processing transitions costs O(ND),
initializing and checking blocks O(Σₘ dₘ²), and solving O(Σₘ dₘ³).

## Independent Cartesian check

[The pin script](pin.py) uses the vector representation of spin 1.
The trace, antisymmetric part and symmetric traceless part of a
two-index tensor carry J = 0, 1 and 2. Thus the same unit projector
is (I + Swap)/2 − vvᵀ/3 with v = |xx⟩ + |yy⟩ + |zz⟩.
The script constructs a single projector tensor tensored with the
spectator identity using NumPy 2.6.0 `kron` (`numpy/lib/_shape_base_impl.py`).
It moves both row and column axes with `moveaxis`, independently
accumulates the full open matrix and adds the closing term.
SciPy 1.18.1 `scipy.linalg.eigvalsh(driver="evr")`
(`scipy/linalg/_decomp.py`, via `eigh` and LAPACK DSYEVR) gives the
full spectra. This uses O(D²) memory, O(ND²) assembly and O(D³) solve
time. Each JSON line reports the gap above all zero modes.

[The tests](test_aklt.py) check symmetry, idempotence and the four
zero and five unit bond eigenvalues to absolute tolerance 10⁻¹³.
For N = 4, 5, 6 they compare all sorted levels and pinned gaps to
absolute tolerance 10⁻¹¹ with zero relative tolerance. They require
finite levels, E₀ ≥ −10⁻¹¹ and count |E| ≤ 10⁻¹¹ as zero.
The two spin-½ edges give a singlet and a triplet, with zero-mode
counts 1, 2, 1 at M = −1, 0, 1. The ring has only a singlet at M = 0.
As a control, the open spectrum must fail the ring uniqueness check
and miss its pinned first spacing.

Exact diagonalization has no sampling error. The tolerances cover
floating-point roundoff. The size dependence of the gaps is physical,
and these small systems do not determine the thermodynamic gap.
