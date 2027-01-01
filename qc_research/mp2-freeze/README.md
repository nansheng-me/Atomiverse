# Frozen-core MP2 under occupied permutations

Freezing an orbital by its old position can silently change the correlation
energy. This offline CPU example checks which positions to exclude and the
resulting unscaled, closed-shell MP2 correlation energy in Hartree (Ha).

Run from the worktree root with the research environment already available.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/mp2-freeze/pin.py
bash qc_research/check.sh mp2-freeze
PYTHONPATH=qc_research/mp2-freeze "$py" -B - <<'PY'
from test_mp2_freeze import correlation_energy, frozen_slots, reordered_model

order = (1, 2, 0, 3)
slots = frozen_slots(order, (0,))
print(slots.tolist(), correlation_energy(*reordered_model(order), slots))
PY
```

The example gives slot `[2]` and about −0.01474070941215 Ha. Indices start
at zero. The permutation `order[k]` gives the original occupied label at new
slot `k`. For original frozen labels F, gathering their Boolean mask by
`order` selects the inverse image of F. The test checks the slots exactly
by looking up each frozen label with `order.index`.

## Model and calculation

The canonical occupied energies are (−5, −2, −1, −1/2) Ha and the virtual
energies are (1/2, 1) Ha. With local virtual offsets a and b, let
q = 2i + a + 1 and r = 2j + b + 1. The real chemist's integral
G[i,a,j,b] = (ia|jb) = (qr + 16 δ(q,r))/1024 Ha defines a symmetric positive
definite pair matrix. The occupied energies and both occupied axes of G move
together. Virtual labels stay fixed.

`correlation_energy(occupied, virtual, ovov, slots)` takes current-order
float64 arrays with b contiguous and the excluded occupied slots. For active
occupied i and j and all virtual a and b it computes

```text
d[i,a] = ε[i] − ε[a]
D = d[i,a] + d[j,b]
E = Σ(i,j,a,b) G[i,a,j,b] (2 G[i,a,j,b] − G[i,b,j,a]) / D .
```

Each surviving term maps to its original term by the occupied permutation.
The CPU calculation precomputes the gaps and gathers active j blocks for one
i at a time. It reuses the denominator buffer for amplitudes and exchanges
a and b by index order in the contraction. For N occupied, m active and V
virtual orbitals, work is O(N + m²V²) and scratch is O(N + mV²), excluding
the supplied integral tensor. The example assumes valid permutations, distinct
in-range labels and a positive gap. It covers a synthetic pretransformed model
only, with no SCF, orbital optimization, integral transformation or GPU run.

## Independent check

[The pin script](pin.py) uses exact rational arithmetic and original labels.
For occupied spin orbitals I=(i,s), J=(j,t) outside F and virtual spin
orbitals A=(a,u), B=(b,w), it sums

```text
M = δ(s,u) δ(t,w) G[i,a,j,b] − δ(s,w) δ(t,u) G[i,b,j,a]
E = Σ(I<J, A<B) M² / D .
```

Ordering each pair once accounts for the factor 1/4 in the full spin-orbital
index sum. Summing the spin deltas gives the restricted expression above.
Only the immutable model inputs are shared. The [tests](test_mp2_freeze.py)
replay the exact fractions with frozen labels supplied as both tuples and
one-shot iterators, then check all 24 permutations for F empty,
{0}, {0,1} and {1}. Energies must be finite and agree within 1e-12 Ha
absolute with zero relative tolerance.

For the example permutation, freezing stale slot 0 excludes original label 1.
The resulting energy must match the {1} pin, differ from the {0} pin by
more than 1e-8 Ha and fail the same 1e-12 Ha comparison against {0}.

The conventions follow PySCF 2.15.1. In `mp/mp2.py`, `get_frozen_mask`
uses current positions for a list and a prefix for an integer.
`_ChemistsERIs._common_init_` and `_make_eris` select orbitals and build the
active integrals for `kernel`. The spin selection and normalization follow
`_make_eris_incore` and `kernel` in `mp/gmp2.py`. Replaying the pins needs
only the Python standard library.
