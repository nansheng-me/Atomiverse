# Ordered occupied pairs in MP2

This CPU research example resolves the unscaled correlation energy of a real
canonical closed-shell RHF reference into opposite-spin (OS) and same-spin
(SS) matrices. It assumes a positive occupied-to-virtual gap. Each matrix
uses **ordered** spatial indices. Sum every entry once, including the diagonal.
An unordered off-diagonal pair would contribute twice the displayed value.

## Run

From the worktree root with the offline environment active, run the water
regression and print the pair correlation matrix in Hartree.

```bash
slug=r98-mp2-orbital-pairs
bash qc_research/check.sh "$slug"
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
import json
from pathlib import Path
import pairs

water = json.loads(Path(pairs.__file__).with_name("water.json").read_text())
os, ss = pairs.closed_shell_pairs(water["eps_Ha"], water["ovov_Ha"])
print(os + ss)
print("OS, SS and correlation (Ha)", os.sum(), ss.sum(), (os + ss).sum())
PY
```

Both `closed_shell_pairs` and `spin_pairs` take orbital energies (occupied
first) and chemists' integrals `G[i,a,j,b] = (ia|jb)`, all in Hartree.
For O occupied and V virtual orbitals the input shapes are `(O+V,)` and
`(O,V,O,V)`. The result has shape `(2,O,O)` in OS, SS order.

## Two reductions

For fixed occupied indices i and j let g be the virtual matrix with entries
`G[i,a,j,b]`. Write `Δ = (ε[i] − ε[a]) + (ε[j] − ε[b])` for virtuals a and b.
Both paths subtract each virtual energy before adding the two differences.
Adding occupied energies first can round away a small splitting when the
energy zero moves. The regression shifts all energies by −1 Ha with exactly
representable inputs and checks the analytic one-virtual pair at gaps of
2⁻²⁰ and 2⁻⁵² Ha.

The closed-shell path computes

```text
OS[i,j] = Σ_ab g[a,b]² / Δ
SS[i,j] = Σ_ab (g[a,b] − g[b,a])² / (2Δ).
```

It precomputes the occupied-virtual differences and reduces each fixed-i
slab over a and b. The explicit spin path instead fixes a and b and sums
over occupied spins σ, τ and virtual spins u, v for the whole i,j matrix.
With brackets denoting truth values, each contribution is

```text
W = [σ=u][τ=v] g[a,b] − [σ=v][τ=u] g[b,a]
contribution = W² / (4Δ).
```

The quarter cancels double counting of both occupied and virtual pairs.
For unequal occupied spins the two virtual orderings give equal sums after
exchanging a and b. For equal spins the two spin choices give the half
factor in SS. Symmetry of (ia|ib) makes SS[i,i] zero. Both reductions
take work proportional to O²V². After input conversion and finite-value
checks, the closed-shell reduction needs scratch space proportional to OV²
and the explicit spin reduction needs O². Input validation can temporarily
allocate a boolean mask the size of the integral tensor.

## Independent pin

[pin.py](pin.py) uses PySCF 2.15.1 on neutral singlet water in STO-3G.
The oxygen is at (0, 0, 0.1173) Å and the hydrogens at
(0, ±0.7572, −0.4692) Å. One RHF calculation with `conv_tol=1e-12`
supplies five occupied and two virtual orbitals. The full MP2 calculation
reuses its `ao2mo()` result, including the integrals saved in [water.json](water.json).

For each channel F(S) is the scalar MP2 correlation component with all
occupied orbitals outside S frozen. All runs retain both virtuals, reuse the
same RHF solution and disable amplitude retention. Freezing restricts both
occupied sums. Exchanging i with j and a with b preserves the contribution,
so the five singleton and ten two-orbital calculations give

```text
P[i,i] = F({i})
P[i,j] = P[j,i] = (F({i,j}) − P[i,i] − P[j,j]) / 2.
```

The sixteenth, unfrozen calculation checks both sums. The published
[water spin test](../../python/tests/test_hf_bindings.py#L330-L346) gives
OS −0.033515820085086 Ha and SS −0.002029831561832 Ha within 1e-8 Ha.
The fixed-input tests use 1e-12 Ha absolute, zero relative tolerance and
reject nonfinite data. A swap and a cycle permute the occupied energies and
both occupied integral axes together, moving both spins of each orbital.
Keeping stale labels preserves totals but fails the pair check. Permuting
energies alone also fails by more than 1e-8 Ha in each channel.

To regenerate separately, keep the shell variables above and set `TMPDIR`
to the item's scratch directory.

```bash
mkdir -p "${TMPDIR:?Set the assigned scratch directory}"
export PYSCF_TMPDIR="$TMPDIR" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -B "qc_research/$slug/pin.py" > "$TMPDIR/water.json"
cmp "qc_research/$slug/water.json" "$TMPDIR/water.json"
```

Byte equality assumes identical orbital phases and rounding. Across builds
compare numeric fields at 1e-12 Ha, allowing one consistent sign per orbital
on all four integral axes. The pair energies are phase invariant.

Source conventions in PySCF 2.15.1 come from `scf/hf.py` (`RHF`, `kernel`),
`mp/__init__.py` (`MP2`), `mp/mp2.py` (`get_frozen_mask`, `_make_eris`,
`MP2Base.kernel`, `kernel`) and `mp/gmp2.py` (`_make_eris_incore`, `kernel`).
