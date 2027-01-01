# Occupied tiles for unrestricted MP2

This CPU simulation checks the occupied intervals and scratch budget for a
real, canonical, all-electron UHF reference. It uses dense chemist's AO
integrals and unscaled energies in Hartree. It makes no device measurements.

## Run from the worktree root

```bash
bash qc_research/check.sh gpu-mp2-tile
```

The example below runs the pinned water cation with a synthetic reduction
reserve of one byte per term rounded up to 32 bytes. With 11,972 bytes it
should print width 3, alpha widths 3 and 2, and beta widths 3 and 1.

```bash
set -euo pipefail
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=qc_research/gpu-mp2-tile "$py" -B - <<'PY'
import json
from pathlib import Path
from pyscf import gto
from tile import simulate

row = json.loads(Path("qc_research/gpu-mp2-tile/oracle.jsonl").read_text())
eri = gto.M(**row["molecule"], verbose=0).intor("int2e", aosym="s1")
result = simulate(eri, row["coefficients"], row["energies_ha"], row["occupied"],
                  budget=11972, free=50000, reserve=lambda m: 32 * ((m + 31) // 32))
print(result.plan.width, result.plan.peak_bytes)
print([(t.block, t.stop - t.start) for t in result.tiles])
print(result.energies)
PY
```

Use `plan(n, occupied, budget, free, reserve)` alone to inspect large shapes.
Pass integer byte counts and a deterministic function from a positive term
count to nonnegative integer bytes. For execution, `simulate` also takes finite
FP64 integrals of shape (N,N,N,N) in C or Fortran order, MO coefficients
(2,N,N) with orbitals in columns, and orbital energies (2,N). The spin order
is alpha then beta, occupied columns first. Supply both spin arrays even
when an occupation is zero. Each backend can consume these inputs and return
the same `Result` with its plan, executed tiles and byte ranges. The energies
are (aa, ab, bb, OS, SS, correlation), with OS = ab and SS = aa + bb.

## Memory calculation

The model follows `MP2Device::build` and `evaluate` in
`src/cuda/scf/mp2.cu`. For spin s let the occupied count be oₛ and
the virtual count vₛ = N − oₛ. Include aa or bb only with at least two
occupied and two virtual orbitals for that spin. Include ab once if both
spins have at least one of each. With no blocks only 84 bytes are needed.

For candidate width B, split each left occupied range into consecutive
half-open intervals of actual width w ≤ B. Let V be the maximum active
left virtual count. The modeled peak in bytes is

```text
84 + 8 B (N³ + V N²) + max over actual tiles R(w vₛ oₜ vₜ).
```

The fixed allocation assumes eight-byte alignment for a 56-byte packet and
24-byte channels, plus four bytes for mapped status. R is the supplied
reserve. The model excludes inputs, allocator overhead, host objects and
library internals. Actual device reduction storage would need a device query.

The planner scans down from the largest active left occupation capped by
B N³ ≤ 2³¹ − 1 and transform capacity. It accepts the largest width within
min(budget, free − floor(free/5)). R can be nonmonotone, so both full and
residual widths matter. Insufficient storage raises `MemoryError` before
allocating buffers. An active AO cube beyond int32 raises `OverflowError`.

## Energy and validation

Four matrix contractions transform one AO index at a time, costing O(N⁵)
overall. The first two are shared for aa and ab. For each tile the first
buffer initially holds (i,ν,λ,σ) and the second holds (i,a,λ,σ). The first
then holds adjacent (i,a,j,σ) and (i,a,j,b) slices. They fit because
oₜ(N + vₜ) = N² − vₜ². The reduction reuses two planes of the consumed
third-stage slice, streaming one b at a time. Each tile reports local
half-open byte ranges. `live_ends` gives the largest end in each buffer,
which can be smaller than its capacity.

For G = (ia|jb), X = (ib|ja) and D = (εᵢ − εₐ) + (εⱼ − εᵦ) < 0,
sum G²/D for ab and (G − X)²/(4D) for each same-spin block. Swapping
a and b preserves D, so summing the latter gives the same energy as
G(G − X)/(2D) in PySCF 2.15.1 `mp/ump2.py`, functions `kernel` and
`_make_eris`. Nonfinite input or results and nonnegative denominators fail.

The independent test uses P[(μ,ν),(i,a)] = C[μ,i] C[ν,a] and Pₛᵀ ERI Pₜ.
Pair symmetry lets it sum same-spin terms only for i < j and a < b with
weight one. Absolute tolerances are 1e-11 Ha for all dense comparisons and
1e-10 Ha for the PySCF spin and total correlation pins, with zero relative
tolerance. The integer oracle enumerates every interval at every candidate
width. Counts, offsets and bytes must agree exactly. Negative controls
remove the ab tail or omit its reduction peak. The (32,3,2) case checks
planning only. Modified occupations exercise array boundaries and do not
represent additional self-consistent states.

The oracle uses the geometry of `water_frame` in `python/tests/test_hf_bindings.py`,
charge +1, spin 1, Cartesian STO-3G and no frozen orbitals. To regenerate
the single JSON line offline, set TMPDIR to an existing assigned scratch
directory first. The pin checks convergence and a diagonal MO Fock matrix
within 1e-9 Ha before calling PySCF UMP2.

```bash
set -euo pipefail
test -d "${TMPDIR:?Set TMPDIR to the assigned scratch directory}"
export PYSCF_TMPDIR="$TMPDIR" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/gpu-mp2-tile/pin.py > qc_research/gpu-mp2-tile/oracle.jsonl
```

### Binary64 range checks

The ordinary reduction keeps the two scratch planes above. If NumPy reports
an arithmetic exception, the CPU model replays just that occupied tile from
its original FP64 integrals and energies. It evaluates each spin-weighted
quotient as a rational number before converting to binary64 and using
`math.fsum`. This avoids losing finite terms to a premature square or gap
overflow. It does not recover data lost in the preceding AO transform, or
terms whose final weighted value rounds to zero. The scalar fallback can
be slower and is outside the modeled device storage. The CUDA kernel is
unchanged.
