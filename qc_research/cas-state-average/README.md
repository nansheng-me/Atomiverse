# State-averaged active-space densities

`state_average(roots, weights)` computes the spin-summed one- and two-particle
reduced density matrices (RDMs) for an incoherent ensemble. This standalone
NumPy calculation runs on the CPU. Supply real CI coefficients with shape
`(number of roots, n, n)` in a common orthonormal basis of `n` spatial orbitals.
Each root has one alpha and one beta electron. The routine takes supplied states
as given, without solving for orbitals, checking mutual orthogonality or
selecting roots.

Each root must have unit squared norm. Supply a vector of finite nonnegative
probabilities, one per root, summing to one. Both checks use an absolute
tolerance of `1e-12`. Each sum uses at least float64 precision and preserves
wider input precision. Invalid inputs raise `ValueError`, including an invalid
zero-weight root. The density calculation converts the accepted roots and
weights to float64 without renormalizing them.

## Example

From the worktree root, mix a pair in orbital 0 with an open-shell singlet.
The returned float64 arrays have shapes `(n, n)` and `(n, n, n, n)`.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/cas-state-average "$py" -B - <<'PY'
import numpy as np
from state_average import state_average

closed = np.diag([1.0, 0.0])
opened = np.array([[0, 1], [1, 0]]) / np.sqrt(2)
one, two = state_average([closed, opened], [0.75, 0.25])
np.testing.assert_allclose(one, np.diag([1.75, 0.25]), atol=1e-12, rtol=0)
np.testing.assert_allclose(two[0, 0, 0, 0], 1.5, atol=1e-12, rtol=0)
PY
```

## Contraction

For a root with amplitude `C[i,j]` on the determinant with alpha in orbital
`i` and beta in `j`, tracing out either spin gives the two terms of the
one-particle density. Only opposite-spin pairs survive in the two-particle
density. With spin sums implicit, the two possible spin orders give

```text
γ[p,q]     = ⟨a†(q) a(p)⟩             = (C Cᵀ + Cᵀ C)[p,q]
Γ[p,q,s,t] = ⟨a†(p) a†(s) a(t) a(q)⟩ = C[p,s] C[q,t] + C[s,p] C[t,q].
```

Average each density with the probabilities. Linearity allows the second
pair term to be added by exchanging the two index pairs after accumulation.
The CPU stores the outer product in `psqt` memory order and exposes `pqst`
indices. For R roots and K nonzero weights, validation costs O(R n²),
the partial traces O(K n³) and pair formation O(K n⁴). Two dense fourth-order
arrays suffice regardless of root count, in addition to the input coefficients
and any float64 conversion. Dense pair storage limits the orbital count.

## Independent check

Run the scoped regression from the worktree root.

```bash
bash qc_research/check.sh cas-state-average
```

[The pin generator](pin.py) uses PySCF 2.15.1. In a diagonal one-body model
with orbitals u = (3,4)/5 and v = (−4,3)/5, the normalized singlets are
u uᵀ and (u vᵀ + v uᵀ)/√2. Their one-particle densities are 2u uᵀ and I.
The generator checks their Gram matrix and calls
`fci/direct_spin1.py::make_rdm12` separately for each. An unrun H₂/STO-3G
CASCI supplies solver metadata for the 75%/25% mixture.
`mcscf/casci.py::CASBase.state_average` selects
`mcscf/addons.py::StateAverageFCISolver.make_rdm12`, which calls
`states_make_rdm12` and contracts the root index independently for each tensor.

The oracle builds signed substitutions in `fci/cistring.py::gen_linkstr_index`.
`fci/rdm.py::make_rdm12_spin1` calls `lib/mcscf/fci_rdm.c::FCIrdm12_drv`,
where `FCIrdm12kern_sf` contracts the substituted vectors from `FCI_t1ci_sf`.
`fci/rdm.py::reorder_rdm` removes the one-body anticommutator and averages
particle permutations. To reproduce [the saved tensors](pin.json) offline,
set `TMPDIR` to the assigned scratch directory and run

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "${TMPDIR:?Set the assigned scratch directory}"
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/cas-state-average/pin.py > "$TMPDIR/pin.json"
cmp "$TMPDIR/pin.json" qc_research/cas-state-average/pin.json
```

The tests compare every entry at both pure limits and the mixture with
absolute tolerance `1e-12`, zero relative tolerance and no matching NaNs.
Both particle traces equal two. The negative control forms a single coherent
state with amplitudes √0.75 and √0.25. Its traces still pass, but cross terms
must fail both tensor comparisons and shift the u,v one-body element by
more than 0.1. Changing the sign of one root leaves the true ensemble unchanged.
