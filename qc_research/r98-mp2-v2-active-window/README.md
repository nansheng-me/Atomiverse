# Frozen occupied orbital and interior virtual window in MP2

This CPU example computes the canonical closed-shell MP2 correlation energy
in Hartree (Ha). The occupied orbitals remain doubly occupied in the reference
even when frozen. The selection changes only the allowed double excitations.
The orbital energies and real integrals are synthetic and fixed. There is no
SCF relaxation, molecular total energy, or device calculation.

## Run from the worktree root

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-mp2-v2-active-window
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
import numpy as np
from model import ENERGY_100, correlation, integrals

eps = np.array(ENERGY_100) / 100
opposite, same = correlation(eps, integrals(), range(7), (1, 2), (4, 5))
print(opposite + same, "Ha")
PY
```

Pass the storage labels in the same order as the energies, occupied block
first. Supply a one-dimensional sequence with one unique label per orbital
across both blocks. Pass each active selection as a one-dimensional sequence
of distinct labels from its own block. To select virtual orbital 4 alone,
pass `(4,)`. Invalid storage labels or selections, including scalars and
nested sequences, raise `ValueError` before the energy calculation.
The result gives opposite-spin and same-spin contributions in that order.

## Model and independent calculation

Rows of each factor refer to occupied labels (0, 1, 2) and columns to
virtual labels (3, 4, 5, 6). The integer inputs shared by the calculations are

```text
100 ε/Ha = (-173, -82, -51, 9, 23, 48, 91)
A = [[ 2,-1, 4, 3], [5, 2,-3,1], [-2,4, 1,-5]]
B = [[ 1, 3,-2, 4], [3,-1, 5,2], [ 4,2,-4, 1]]
```

For each pair of transitions define real chemist integrals and a signed
denominator in Ha,

$$
G_{ia,jb}=(A_{ia}A_{jb}+B_{ia}B_{jb})/1000,\qquad
\Delta_{ijab}=\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b.
$$

[The exact pin](pin.py) expands each active spatial label into both spins.
It takes unordered pairs of distinct occupied spin orbitals and unordered
pairs of distinct virtual spin orbitals. Each pair of pairs contributes
$M^2/\Delta_{ijab}$ once, with

$$
M=\delta_{\sigma\mu}\delta_{\tau\nu}G_{ia,jb}
 -\delta_{\sigma\nu}\delta_{\tau\mu}G_{ib,ja}.
$$

Changing either pair order only changes the sign. An ordered spin sum would
count each determinant four times. The pin uses integer factors and exact
fractions, splitting contributions by whether the two occupied spins agree.

Summing over spins gives the [restricted calculation](model.py). Opposite
spins contribute $G^2/\Delta$ and equal spins contribute
$G(G-G_{ib,ja})/\Delta$ after summation over **ordered** spatial indices,
including $i=j$ and $a=b$. Thus

$$
E^{(2)}=\sum_{ijab}\frac{G_{ia,jb}(2G_{ia,jb}-G_{ib,ja})}{\Delta_{ijab}}.
$$

The CPU calculation forms the dense pair matrix by multiplying the two-column
factor matrix by its transpose. It selects both occupied and both virtual
axes by label, then uses the same positions for the energy gaps. Exchange
swaps the two virtual axes without copying. For $N$ full occupied–virtual
pairs the matrix takes $O(N^2)$ time and storage. For $o$ active occupied
and $v$ active virtual orbitals the contraction takes $O(o^2v^2)$ operations
with $O(ov^2)$ amplitude storage for one occupied slice.

The integral order follows [the local fixture](../fixtures/gw/gw.py#L23-L28).
Reference conventions come from PySCF 2.15.1, `pyscf/mp/mp2.py`
(`get_frozen_mask`, `_ChemistsERIs._common_init_`, `_make_eris`, `kernel`)
and `pyscf/mp/gmp2.py` (`_make_eris_incore`, `kernel`). The offline pin
enumerates determinants directly and requires no reference engine.

## Regression checks

| Occupied labels | Virtual labels | Correlation (Ha) |
| --- | --- | ---: |
| 0, 1, 2 | 3, 4, 5, 6 | −0.01537186238352972 |
| 1, 2 | 3, 4, 5, 6 | −0.010601269832217737 |
| 0, 1, 2 | 4, 5 | −0.0030830648408246425 |
| 1, 2 | 4, 5 | −0.0015984188276061881 |

Freezing 0 and keeping 4 and 5 gives −0.0015356737295669724 Ha from
opposite spins and −0.00006274509803921569 Ha from equal spins.

[The tests](test_active_window.py) repeat the checks with new-to-old order
`[1, 2, 0, 5, 6, 4, 3]` applied to labels, energies and all four integral
axes. The active positions become `[0, 1]` and `[0, 2]` within their respective
blocks. Using the stale positions selects occupied labels 2 and 0 and virtual
labels 6 and 4, giving −0.001409729434694027 Ha. The discrepancy must exceed
$10^{-4}$ Ha. All numerical pins use absolute tolerance $10^{-12}$ Ha and
zero relative tolerance.
