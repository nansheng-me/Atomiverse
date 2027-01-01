# Virtual triple multiplicities in restricted CCSD(T)

This CPU example counts orderings of three virtual spatial-orbital labels.
Occupied indices remain fully ordered. It computes no amplitudes, spin
adaptation, integrals or energies.

Run from the worktree root in Bash.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/cc-triples "$py" -B - <<'PY'
from triples import multiplicity, virtual_triples

print(multiplicity(2, 0, 2))  # 3
print(list(virtual_triples(2)))
# [(0, 0, 0, 1), (1, 0, 0, 3), (1, 1, 0, 3), (1, 1, 1, 1)]
PY
bash qc_research/check.sh cc-triples
```

## Counting rule

For a nonnegative integer `v`, `virtual_triples(v)` streams integer tuples
`(a, b, c, m)` in lexicographic order with `0 <= c <= b <= a < v`.
Zero orbitals give an empty sequence. A negative count raises `ValueError`
on iteration. The nested bounds visit each multiset once, using constant
auxiliary space and time proportional to the number of rows
`K = v(v+1)(v+2)/6`.

The six permutations of the slots include redundant swaps of identical
labels. If label r occurs nᵣ times, each ordering appears ∏ᵣ nᵣ! times.
Thus `multiplicity(a, b, c)` returns 3! / ∏ᵣ nᵣ! for any input order.
The counts are 6 for distinct labels, 3 for one repeated pair and 1 for
three equal labels. Their sum over the K rows is v³.

## Relation to the energy

In PySCF 2.15.1, `pyscf/cc/ccsd_t_slow.py` (lines 29–137, `kernel` and
`r3`) scales the denominator by ∏ᵣ nᵣ!, contracts six simultaneous
permutations of occupied and virtual slots and doubles the result. The
outer energy factor is therefore 2m/6 = m/3. With three identical virtual
labels the permuted sum is symmetric in the occupied indices. The `r3`
coefficients sum to 4 + 1 + 1 − 2 − 2 − 2 = 0, so the energy contribution
vanishes. This is why `CcsdSpatialCycle::triples` in
`src/cpu/scf/ccsd_triples.cpp` skips that case. The raw count remains 1.

## Independent reference

Regenerate the checked-in JSON Lines file offline from the worktree root.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/cc-triples/pin.py > qc_research/cc-triples/pins.jsonl
```

For each of 0, 1, 2, 3 and 5 orbitals, `pin.py` visits all v³ ordered
tuples with `itertools.product`, sorts each tuple in descending order and
counts keys with `collections.Counter`. It emits `v` and the complete sorted
`rows` table without importing the CPU implementation. Tests regenerate
the reference, compare every key and count exactly (`atol = rtol = 0`),
reject duplicates and check the partition sum. The negative control must
reject a copied table with the count of (2, 2, 0) changed from 3 to 6.
