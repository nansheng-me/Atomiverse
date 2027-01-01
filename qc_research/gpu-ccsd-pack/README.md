# Spin-conserving UCCSD doubles packing

This CPU simulation checks the packed excitation order and every entry of
the corresponding spin-orbital tensors. It uses real, dimensionless float64
amplitudes. It does not solve CCSD, execute device code, or measure GPU speed.
The product's private decoder is outside the Python binding. This model
tests the layout independently of the product.

## Run offline

From the worktree root, run the scoped tests and print the five analytic
reference records, one JSON object per line.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
bash qc_research/check.sh gpu-ccsd-pack
"$py" -B qc_research/gpu-ccsd-pack/pin.py
```

Use the same shell for the following example. All indices are zero-based.

```bash
PYTHONPATH=qc_research/gpu-ccsd-pack "$py" -B - <<'PY'
import numpy as np
from packing import Layout

layout = Layout(5, 3, 2)
assert layout.sizes == (6, 3, 6, 3, 36)
assert layout.decode(18) == (0, 3, 0, 2)
vector = np.arange(1, 55, dtype=np.float64)
t1, t2 = layout.unpack(vector)
assert t2[0, 3, 0, 2] == 19 and t2[3, 0, 0, 2] == -19
np.testing.assert_array_equal(layout.pack(t1, t2), vector)
PY
```

`Layout(n, oa, ob)` takes a positive number of spatial orbitals per spin and
occupations between zero and `n` inclusive. With $v_σ=n-o_σ$, let
$O=o_α+o_β$ and $V=v_α+v_β$. Each axis lists α before β.
`decode(k)` returns a singles coordinate $(i,a)$ or a doubles coordinate
$(i,j,a,b)$. `unpack(vector)` returns T1 of shape $(O,V)$ and T2 of shape
$(O,O,V,V)$. `pack(t1,t2)` requires finite spin-conserving inputs with T2
antisymmetric under each pair exchange. It checks shapes and real numeric
types and reads only canonical entries. It does not check finiteness or
repair violations of the symmetry contract. Empty sectors consume no slots.

## Ordering and exchange signs

The order follows `spin_conserving_excitations` in
`src/cpu/scf/internal/uccsd_cycle.cpp` and `Excitation::unpack` in
`include/atomiverse/cuda/scf/internal/uccsd.cuh`. The five consecutive
sectors have lengths, with $C(x)=x(x-1)/2$,

| Sector | Length | Spin-local order |
| --- | --- | --- |
| α singles | $o_α v_α$ | $i v_α+a$ |
| αα doubles | $C(o_α) C(v_α)$ | occupied pair, then virtual pair |
| β singles | $o_β v_β$ | $i v_β+a$ |
| ββ doubles | $C(o_β) C(v_β)$ | occupied pair, then virtual pair |
| αβ doubles | $o_α o_β v_α v_β$ | $((i o_β + j)v_α + a)v_β + b$ |

For like spins take $i>j$ and $a>b$. There are $C(i)$ pairs before
row $i$, so the local rank is $(C(i)+j) C(v_σ)+C(a)+b$.
For a pair rank $p$, integer square root gives the unique row
$i=(1+\operatorname{isqrt}(1+8p))\mathbin{//}2$ and $j=p-C(i)$.
Mixed pairs put α first in each pair. Add $o_α$ to β occupied indices
and $v_α$ to β virtual indices to get dense coordinates.

The CPU gather uses broadcast strict lower triangles for like spins and
copies the mixed block in C order. Expansion writes
$T_{ijab}=T_{jiba}=x$ and $T_{jiab}=T_{ijba}=-x$. Each allowed orbit has
one canonical member, so these writes are disjoint. Diagonals and forbidden
spin combinations remain zero. For fixed-width indices, decoding one rank
takes constant work and space. For float64 inputs packing takes work
proportional to vector length, with temporary pair indices and one
same-spin block at a time. Expansion also initializes $OV+O^2V^2$
dense elements. Use small systems when materializing the full tensor.

## Independent check

`pin.py` enumerates dense coordinates in lexicographic order. It excludes
repeated pairs and mismatched counts of β spins. It sorts equal spins
descending and different spins α first, multiplying both permutation signs.
For canonical coordinates $(p,q,r,s)$ it assigns the positive label
$1+((pO+q)V+r)V+s$. Singles use $-(1+iV+a)$. These are exactly
representable integers for the pin cases. Filtering canonical coordinates
into separate sector lists gives an ordered vector without pair ranks.
Both directions are checked separately with finite values, identical shapes
and **atol = rtol = 0**. The inputs $(n,o_α,o_β)$ cover unequal strides,
missing pairs, an empty β occupied space and an empty α virtual space.

The offline cross-check used PySCF 2.15.1 `cc/uccsd.py`
(`amplitudes_to_vector`, `vector_to_amplitudes`), `cc/ccsd.py`
(the s4 conversions and `_unpack_4fold`) and `cc/addons.py`
(`spatial2spin` with explicit α then β labels for occupied and virtual spaces).
The executable pin requires only NumPy and the standard library.

## Negative control

Run this last in the same shell. Swapping the first two mixed slots changes
eight signed entries. The command prints `79.0 78.0` for the first mismatch
and deliberately exits nonzero with an assertion failure. The unit test
checks that the same comparison rejects the corruption.

```bash
PYTHONPATH=qc_research/gpu-ccsd-pack "$py" -B - <<'PY'
from packing import Layout
from pin import reference
from test_packing import assert_exact

_, vector, _, expected = reference(5, 3, 2)
wrong = vector.copy()
wrong[[18, 19]] = wrong[[19, 18]]
_, actual = Layout(5, 3, 2).unpack(wrong)
print(actual[0, 3, 0, 2], expected[0, 3, 0, 2], flush=True)
assert_exact(actual, expected)
PY
```
