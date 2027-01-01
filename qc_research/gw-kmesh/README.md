# Periodic k + q on a full mesh

Use `map_k_plus_q(mesh, q_steps)` to look up the final state and the
reciprocal vector needed to reconstruct a momentum transfer. Run this CPU
example from the research checkout root.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/gw-kmesh "$py" -B - <<'PY'
from kmesh import map_k_plus_q

destination, G = map_k_plus_q((2, 3, 1), (1, -1, 2))
print(destination.tolist())  # [5, 3, 4, 2, 0, 1]
print(G[0].tolist())         # [0, -1, 2]
PY
```

## Convention and cost

Both arguments are integer triples. For positive dimensions `n`, label
`a` runs from zero through `n-1` on each axis. Order the `N=n_x n_y n_z`
sources and destinations in C order with z fastest. In fractional reciprocal
coordinates, take a common origin `o`, representatives `k_a=o+a/n`,
and a signed transfer `q=t/n` for steps `t`. Division is componentwise.

```text
a + t = n G + b,    0 <= b < n
k_a + q = k_b + G
```

Euclidean division gives a unique quotient G and remainder b even for
negative steps. The common origin cancels. For each source, the signed
integer outputs give the flat index of b in `destination` (shape `(N,)`)
and its reciprocal coefficients in `G` (shape `(N, 3)`). Both arrays
are C-contiguous. Adding a full period keeps the destination and increments
the corresponding wrap. Keep the same representatives throughout.

The CPU computes quotients and remainders once per axis, broadcasts them
and flattens the labels with NumPy. One transfer costs O(N) time and output
space, with O(nx + ny + nz) auxiliary axis data. Reuse the result across
frequencies and process transfers one at a time.

Use full regular grids only. Individually folded, reordered, symmetry-reduced
or irregular points and off-grid transfers are outside the model. Sizes must
allow an addressable wrap array and both outputs must fit in memory. Every
translated label must fit in signed 64 bits. Floats and booleans are rejected.
This research example covers momentum bookkeeping only.

## Independent checks

In PySCF 2.15.1, `pyscf/pbc/gw/krgw_ac.py`, `get_sigma` subtracts the
first scaled point (lines 451–453), matches `-k_i + k_j + q` to an integer
(lines 499–513) and reads `kidx_r[j]` for the plus direction (lines 574–577).
For a canonical full mesh with `q = k_L - k_0`, the equivalent destination
is `get_kconserv(cell, kpts)[j, 0, L]` in `pyscf/pbc/lib/kpts_helper.py`.
These index lookups omit G. The local Γ-only GW fixture has no finite-q data.

[The pin](pin.py) uses exact rational coordinates and exhaustively searches
all destinations for each source. Exactly one difference must have three
unit denominators. Its numerators give G. This O(N²) reference runs offline
with the standard library. Emit one JSON record per case and run the tests
from the checkout root.

```bash
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/gw-kmesh/pin.py
bash qc_research/check.sh gw-kmesh
```

[The tests](test_kmesh.py) require exact index and wrap equality
(`atol=rtol=0`), identity at zero, permutation and inverse consistency.
On Γ and shifted meshes the float64 reconstruction residual must have
Euclidean norm strictly below `1e-12` in fractional units, with zero relative
tolerance. The negative control erases the y wrap at source (0, 2, 0)
while keeping its destination. Run it separately to see the expected
nonzero exit with `AssertionError` and `wrong reciprocal wrap`.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/gw-kmesh "$py" -B -c 'from test_kmesh import lost_wrap_control; lost_wrap_control()'
```
