# Vertical BSE transition basis

`TransitionBasis` indexes electron–hole pairs on the CPU for zero momentum
transfer. Pass the k points in the desired order as positive integer
`(occupied, empty)` counts. Counts can vary by k point. All indices start at
zero. The empty band is an **absolute band index** at the same k point as
the occupied band.

Run this example in Bash from the worktree root with the research environment.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/bse-basis "$py" -B - <<'PY'
from basis import TransitionBasis

basis = TransitionBasis([(2, 3), (1, 2), (3, 1)])
assert basis.size == 11
assert basis.index(0, 1, 4) == 5
assert basis.transition(6) == (1, 0, 1)
assert basis.transition(10) == (2, 2, 3)
PY
```

## Layout

For occupied count O and empty count V at k, the bands satisfy
`0 <= i < O` and `O <= a < O + V`. Store the cumulative sizes
`S[0] = 0` and `S[k+1] = S[k] + O * V`. There are `S[k]` earlier
transitions and `i` complete rows of V empty bands before the current row.
Thus `p = S[k] + i * V + (a - O)`.

For `0 <= p < size`, binary search finds the unique block with
`S[k] <= p < S[k+1]`. Then `i, j = divmod(p - S[k], V)` gives
`i < O` and `0 <= j < V`. The unique quotient and remainder recover
`(k, i, O + j)`, proving both inverse identities.

For K k points, construction and storage cost O(K), `index` costs O(1)
and `transition` costs O(log K). For bulk access, iterate over
`basis.counts` and reshape each consecutive amplitude slice of length
`O * V` to `(O, V)` in C order. The map stores no per-transition arrays.

Use integer indices and counts, excluding booleans. Noninteger values raise
`TypeError`, empty input and nonpositive counts raise `ValueError`, and
out-of-range positions or bands raise `IndexError`. The model assumes
contiguous occupied bands followed by contiguous empty bands. It excludes
fractional occupations, spin labels and finite momentum transfer. It only
maps indices and does not calculate a BSE spectrum.

## Independent check

[The pin generator](pin.py) enumerates each Cartesian product of occupied
and absolute empty band ranges in k order, then assigns positions by
enumeration. It never imports the implementation. Two checks verify the order.

- At each k, [the Γ fixture](../fixtures/bse/bse.py) at revision
  `204de87039f527fc66d8b15243c3b4f5a91bc77c` returns the occupied and empty
  arrays from `solve` with consecutive energies in Hartree and zero integrals.
  [The spin test](../fixtures/bse/test_bse.py) explicitly lists the same
  pairs in `test_full_dyson_and_spin`.
- PySCF 2.15.1 uses row-major gaps from `_get_e_ia` in
  `pyscf/pbc/tdscf/krhf.py` (`TDA.gen_vind`). Its private `_unpack` reads
  consecutive integer tags with 2/0 occupations and identity k partners.
  Each tag at `[k][i, a - O]` must equal the enumerated position.
  This checks the amplitude layout only.

[The pin](reference.json) covers a 2 × 3 Γ block, a singleton and a ragged
mesh. Both directions require exact integer equality (atol = rtol = 0).
The negative control puts the occupied band first in the inner loop.
It must fail at position 1 even though a consistently permuted map could
pass a round trip.

Regenerate and compare the pin offline, then run the scoped regression.

```bash
(
  set -euo pipefail
  export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  source <(grep '^py=' qc_research/check.sh)
  result=$(PYTHONPATH="$PWD" "$py" -B qc_research/bse-basis/pin.py)
  printf '%s\n' "${result:?missing oracle pin}" | cmp - qc_research/bse-basis/reference.json
)
bash qc_research/check.sh bse-basis
```
