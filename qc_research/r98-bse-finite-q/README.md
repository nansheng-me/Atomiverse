# Finite-q BSE pair map

This CPU research example pairs a removed valence state at `k_h` with a
conduction state at `k_e`. The physical hole carries momentum `-k_h`.
All coordinates are fractional in the reciprocal basis. For each hole index
`h` the map returns an electron index and a signed integer vector satisfying

```text
k_h + q = k_e + G.
```

## Run from the worktree root

```bash
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=qc_research/r98-bse-finite-q "$py" -B - <<'PY'
from finite_q import FiniteQMesh

mesh = FiniteQMesh((3, 4, 2))
electron, image = mesh.pairs((1/3, -1/4, 1/2))
print(electron[17], image[17].tolist())  # 6 [1, -1, 1]
hole, reverse = mesh.pairs((-1/3, 1/4, -1/2))
print(hole[6], reverse[6].tolist())  # 17 [-1, 1, -1]
PY
"$py" -B qc_research/r98-bse-finite-q/pin.py
bash qc_research/check.sh r98-bse-finite-q
```

## Mesh and limits

Use a full mesh with three positive integer extents and a transfer with
three finite real components. Both inputs reject Boolean values, masked
components and NumPy dates or durations with `ValueError`. Arrays with
no masked entries are valid. Along each axis,
`k_i = (2i + 1 - n)/(2n)` for `0 <= i < n`. Flatten the points in C order
with the last axis fastest. For N points, the arrays have shapes `(N,)`
and `(N, 3)` and use zero-based indices. Reuse the mesh across transfers
and the returned arrays across band pairs at a fixed transfer.

The common origin cancels between points. Each finite real component of
`q` must give `s = round(n*q)` with `abs(n*q - s) <= 1e-12` and zero
relative tolerance. Both endpoints count. The check scales exact integer
ratios using Python integers, including for fractions constructed with
NumPy integers. Use exact fractions if a floating input would already
have lost a fractional step. After rounding, both `s` and `s + n - 1`
must fit signed 64-bit integers. A noncommensurate transfer or an
out-of-range shifted coordinate raises `ValueError`.

Floor division of `i + s = n*G + j` gives the unique image and electron
coordinate with `0 <= j < n`, including for negative shifts. Adding a
reciprocal lattice vector to `q` adds that vector to every image and leaves
the permutation unchanged. The inverse uses `-q`. The mesh and each
transfer take O(N) work and storage. This example covers momentum labels
only. It excludes symmetry-reduced grids, interpolation and BSE kernels.

## Independent checks

The standalone pin emits JSON rows `[h, e, G]`. Before constructing the grid
it independently checks the three extents and requires three rational
transfer components (integers or `Fraction` values). Supply `Fraction(1, 2)`
for half a reciprocal lattice vector. Floating-point inputs raise
`ValueError` in the exact search. It searches all candidate
electrons for each hole with exact rational coordinates and accepts only
integral differences on all axes. This O(N²) check requires a bijection.
The search converts mesh extents to Python integers before constructing
the grid and does the same for rational transfer numerators and denominators.
This prevents fixed-width overflow in both the coordinates and the images.
For example, on a `(32, 1, 1)` mesh with `q = (63/32, 0, 0)`, hole 31 maps
to electron 30 with image `(2, 0, 0)` even when both the mesh and the
fraction use NumPy 8-bit integers.

The default pin has 24 pairs, 18 with nonzero images. Replacing the first
component of `q` by `1/6` gives no match. Tests compare indices and images
exactly and check fractional conservation to absolute tolerance `1e-12`
with zero relative tolerance.

For a separate index check, PySCF 2.15.1 defines the centered grid in
`pyscf/pbc/gto/cell.py` (`make_kpts` with `with_gamma_point=False`).
In `pyscf/pbc/gw/krpa.py`, `get_kconserv_ria_efficient` subtracts the
first point and the selected shift. Select the row with
`k_shift - k_0 = -q` modulo reciprocal vectors. Recover the images from
the original unreduced transfer. The occupied and virtual ordering follows
`_get_e_ia` in `pyscf/pbc/tdscf/krhf.py`. The local Γ-point BSE fixture
has no finite-q image observable.
