# Restricted MP2 doubles denominators

Use `denominators(eps, nocc)` on the CPU to check the signs and magnitudes of
canonical closed-shell MP2 denominators. Supply a finite real vector of orbital
energies in Hartree (Ha) and an integer occupied count. The first `nocc`
spatial orbitals are doubly occupied. Each space may be unsorted and may
contain ties. Both must be nonempty. NumPy masked arrays are accepted only
when every entry is present. A masked orbital energy or occupied count raises
`ValueError` before conversion.

Run this example from the research worktree root in Bash.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/mp2-denominator "$py" -B - <<'PY'
from denominators import denominators

d = denominators([-0.5, 0.5], 1)
print(d.shape, d[0, 0, 0, 0])  # (1, 1, 1, 1) -2.0
PY
"$py" -B qc_research/mp2-denominator/pin.py
bash qc_research/check.sh mp2-denominator
```

## Sign, layout and limits

For the [diagonal unperturbed Hamiltonian](../../docs/tutorial/methods/scf-mp2.md),
the resolvent uses the reference energy minus the double excitation energy.
With `o = nocc` and `v = len(eps) - o`, the float64 result has shape
`(o, o, v, v)`. Indices are zero-based within each space. Repeated spatial
indices are allowed for opposite spins.

```text
delta[i,a] = eps[i] - eps[o+a]
D[i,j,a,b] = delta[i,a] + delta[j,b]                       (Ha)
```

The implementation subtracts first to preserve small gaps near a common
energy offset. Two broadcast views of the same table produce the result
with consecutive values along `b`. Work and output storage scale as
`o²v²`, with an additional `ov` table. This is a dense, in-memory check.

The largest occupied energy must lie strictly below the smallest virtual
energy after conversion to binary64. Otherwise the function raises
`ValueError` before forming differences, even if an integral would vanish.
Overflow also raises `ValueError`. There is no shift, clipping or gap
threshold. A tiny positive gap can yield a valid negative denominator while
an amplitude overflows or perturbation theory becomes unreliable. This
function does no SCF, integral transformation or full MP2 solve.

## Independent checks

[The offline pin](pin.py) emits one JSON line per spectrum, including inputs,
units and reference values or the expected rejection. It converts each
binary64 energy to an exact fraction and enumerates the ordered differences
of occupied and virtual pair sums, rounding only the result.

For a two-level gap `g` and the [fixture integral](../fixtures/gw/test_gw.py)
`K = (01|01) = 5/16 Ha`, the analytic values are `D = -2g`,
`t = -K/(2g)` and `E_corr = -K²/(2g)`. The tests compare both `K/D` and
`K²/D` to these values. A zero gap requires rejection before division.

The [tests](test_denominators.py) require exact denominators for the
representable dyadic cases, including two distinct near-gap virtual levels.
They also check all 1,024 entries of the [silicon spectrum](../fixtures/si.npz)
with four occupied and eight virtual orbitals. Silicon serves only as a
finite energy vector. Its denominators and the two-level amplitude and
energy use relative tolerance `2e-15` and zero absolute tolerance. NaNs fail.
The negative control replaces the denominator for the next float above
1 Ha with `-1e-8 Ha` in a copy and requires the same comparison to fail.

For comparison, PySCF 2.15.1 uses the same signed differences in
`pyscf/mp/mp2.py` (`RMP2.init_amps`, `kernel`) and forms each occupied slice
with `direct_sum` in `pyscf/lib/numpy_helper.py`. The independent checks
require only NumPy and the Python standard library.
