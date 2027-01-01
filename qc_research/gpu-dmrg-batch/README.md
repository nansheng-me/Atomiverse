# Sector SVD batch packing

This CPU simulation checks the layout for a block-sparse DMRG split. Pass
`pack` an ordered, nonempty iterable of `(ID, matrix)` pairs with distinct,
hashable IDs. Each matrix must be nonempty and 2-D. NumPy must infer a signed
integer, unsigned integer or floating-point dtype, and all entries must remain
finite in `float64`. The dtype check rejects object arrays before conversion.
For example, NumPy infers `object` for `[[2**64]]`. Since `float64` represents
`2**64` exactly, you can pass `np.array([[2**64]], dtype=np.float64)` instead.

If any entry is masked, `pack` raises `ValueError` with the sector ID. It checks
rows and scalars before NumPy conversion, including those in a deque or a
custom Python sequence that implements `__len__` and `__getitem__`. For example,
`pack` rejects the row `[5, 12]` if its second entry is masked, regardless of
the stored value. With both entries visible, the row has singular value 13.
Entries and singular values are dimensionless.
Packing snapshots each matrix before requesting the next pair, so a generator
can reuse a buffer or yield strided views of it. For indexed matrices, packing
checks each row for masks and copies its data before requesting the next row.
This also applies when a row exposes its buffer through `__array__`. For example,
reusing one buffer for `[3, 0]` and then `[0, 4]` packs `[3, 0, 0, 4]` and gives
singular values `[4, 3]`. A mask on the first row raises `ValueError` before
the second read can overwrite it. The packed buffer uses float64.
Each sector keeps its entire thin basis, including zero singular values.
The example covers neither DMRG sweeps nor truncation, complex amplitudes,
device execution or device performance.

## Run from the worktree root

Use Bash with the research interpreter and its installed NumPy and SciPy.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/gpu-dmrg-batch "$py" -B - <<'PY'
import numpy as np
from batch_svd import pack

large = np.array([[2**64]], dtype=np.float64)
assert int(pack([("q", large)]).values[0]) == 2**64

sectors = [("a", [[3], [4]]), ("b", [[-2, 0]]), ("c", [[0], [1]])]
batch = pack(sectors)
assert batch.order == (0, 2, 1)
assert batch.offsets == (0, 2, 4, 6)
assert batch.bonds == (0, 1, 2, 3)
for (label, matrix), (u, s, vh) in zip(sectors, batch.svd(), strict=True):
    np.testing.assert_allclose((u * s) @ vh, matrix, atol=1e-12, rtol=0)
    print(label, s)
PY
"$py" -B qc_research/gpu-dmrg-batch/pin.py
bash qc_research/check.sh gpu-dmrg-batch
```

## Physical and logical order

For sector `i` of shape `(m_i, n_i)`, let `k_i = min(m_i, n_i)`.
The `ids` and `shapes` tuples follow input order. Equal shapes share a group.
Groups follow their first occurrence and ties retain input order.
If `i = order[p]`, then `inverse[i] = p`. All boundaries start at zero,
include the terminal length and count elements or basis slots, never bytes.

| Boundary | Increment | Order |
| --- | --- | --- |
| `offsets[p]` | `m_i * n_i` | physical |
| `rows[i]` | `m_i` | input |
| `columns[i]` | `n_i` | input |
| `bonds[i]` | `k_i` | input |

The slice `values[offsets[p]:offsets[p+1]]` stores sector `i` in row-major
order without padding. Each group forms a view of that buffer. The default
solver makes one stacked call to NumPy 2.6.0 `numpy/linalg/_linalg.py::svd`
(LAPACK `gesdd`). A replacement supplied to `batch.svd(solver=...)` receives
a read-only stack of shape `(g,m,n)` and `full_matrices=False`. It must return
arrays of shapes `(g,m,k)`, `(g,k)`, `(g,k,n)` in stack order with descending,
nonnegative singular values. Before scattering a group, `svd` checks all three
shapes and raises `ValueError` with the factor name, actual shape and expected
shape on a mismatch. It snapshots all three factors before the next solver
call, so a replacement solver can reuse its output buffers across groups.
The inverse permutation restores input order.

All factors must be finite. Even finite float64 entries can produce a singular
value outside the default solver's float64 range. For example, the row
`[1.4e308, 1.4e308]` has norm `sqrt(2) * 1.4e308`. If a solver returns an
infinity, NaN or masked entry, `svd` raises `ValueError` naming the factor
and sector ID before scattering that group. A mask cannot hide an overflow
when the factors are copied into ordinary arrays.

Packing and scattering cost linear work in the number of entries and sectors.
The SVDs cost O(Σ mᵢ nᵢ kᵢ) work. Storage is O(Σ mᵢ nᵢ) for snapshots, packed
values and thin outputs, plus solver workspace and linear metadata. Only tests
build a dense direct sum.

## Independent checks

[The pin script](pin.py) prints one JSON record. It enumerates the specified
order `[0, 2, 1, 3, 4]` row by row, counts the three logical boundaries separately,
and calls SciPy 1.18.1 `scipy/linalg/_decomp_svd.py::svd` with LAPACK `gesvd`
on each original matrix. Compare this output with [the saved pin](pin.json).
The rank-deficient sector has spectrum `[3, 0]` and the repeated pair has
`[2, 2]`.

[The regression](test_batch_svd.py) compares all labels, shapes, permutations,
boundaries and packed entries exactly. It checks finite factors, per-sector
spectra, orthonormality and reconstruction with absolute tolerance `1e-12`
and relative tolerance zero for these small bounded inputs. Singular vectors
can change sign or rotate within a degenerate subspace.

For `D = block_diag(*blocks)` from SciPy's
`scipy/linalg/_special_matrices.py::block_diag`, each diagonal block of
`DᵀD` is `AᵢᵀAᵢ`. Placing each thin factor at its row, column and bond
boundaries therefore gives `D = (U * s) @ Vh` with the concatenated sector
spectra. A global SVD loses sector labels and may add zeros for a mixture
of tall and wide blocks. The tests verify that swapping two same-shape
factorizations breaks sector reconstruction and shifting an interior bond
boundary breaks the exact layout check.
