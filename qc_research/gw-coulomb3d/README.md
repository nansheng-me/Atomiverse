# Bulk Coulomb head at long wavelength

Use `coulomb3d.split_coulomb(q, G)` for one momentum transfer on CPU.
Supply Cartesian rows in inverse bohr, with shape `(3,)` for `q` and
`(N, 3)` for `G`. Include exactly one zero vector anywhere in `G`.
The result is `(index, head, regular)`. The zero-based index locates the
original zero vector. The float64 array `regular` keeps the other rows
in input order. Both multipliers have units of Ha·bohr³.

Run this example from the checkout root in Bash.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/gw-coulomb3d "$py" -B - <<'PY'
import math
import numpy as np
from coulomb3d import split_coulomb

G = [[-1, 0, 0], [0, 0, 0], [1, 0, 0]]
index, head, regular = split_coulomb([0.25, 0, 0], G)
assert index == 1
diagonal = np.insert(regular, index, head)
np.testing.assert_allclose(diagonal, 4 * math.pi / np.square([0.75, 0.25, 1.25]))
assert split_coulomb([0, 0, 0], G)[1] is None
PY
```

## Operator and limits

In atomic units, Fourier transformation of the Poisson equation
$-\nabla^2 v = 4\pi\delta$ in the Bloch plane waves gives
$|q+G|^2 v_G(q)=4\pi$. The bare 3D operator is diagonal. No FFT or
cell-volume weights enter the multiplier. At $G=0$ the head is
$h(q)=4\pi/|q|^2$ for every nonzero shift. At exact Γ it diverges,
so the function returns `None`. Only the pole coefficient
$\lim_{q\to0}|q|^2 h(q)=4\pi$ is finite.

The CPU path identifies zero by exact component equality. It contracts
each shifted row with itself, retaining the cross term $2G\cdot q$.
The head and regular rows use the same calculation. Squaring a large
norm can overflow, giving a zero quotient. For a tiny norm, rounding
the square down can push a finite quotient past the float64 limit.
For zero quotients and those in or above the highest float64 exponent
range, the code recomputes $s=|q+G|^2$ as an exact fraction of the
original float64 inputs. Only the Γ head is exempt.

For these exceptional rows, Machin's identity gives
$4\pi=64\arctan(1/5)-16\arctan(1/239)$. Expanding both arctangents
gives alternating terms of decreasing magnitude
$(64/5^n-16/239^n)/n$ for odd $n$. Successive partial sums bracket
$4\pi$. The code compares the bounds with $s$ times the rounding
midpoints $2^{-1075}$ and $2^{1024}-2^{970}$. It refines the bounds
until they prove a range error or both bounds divided by $s$ round
to the same finite positive float64. This terminates because $4\pi/s$
is irrational for nonzero rational $s$ and every midpoint is rational.
Rows share the tightest bounds reached so far. For fixed float64 inputs,
time and storage are linear in $N$. Stream multiple transfers one at a time.

Use finite real inputs suitable for float64. Conversion overflow or
underflow, an extra singularity at $q=-G$ for a nonzero row, and a
multiplier that overflows or rounds to zero raise `ValueError`.
The caller supplies the reciprocal vectors and their units. This model
does no mesh wrapping, neutralization, exchange correction, slab
truncation, Brillouin-zone integration or dielectric screening.

## Independent checks

Run `bash qc_research/check.sh gw-coulomb3d` at the checkout root.
The tests replay [the pin](reference.json) with NumPy. To regenerate
it offline with PySCF 2.15.1, run the following in Bash.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/gw-coulomb3d/pin.py > qc_research/gw-coulomb3d/reference.json
```

[The generator](pin.py) uses PySCF directly. In
`pyscf/pbc/gto/cell.py`, `Cell.reciprocal_vectors` and `get_abs_kpts`
map row coordinates through $B=2\pi(A^T)^{-1}$ for a skew cell with
lattice rows $A$ in bohr. The integer triplets label the zero row.
In `pyscf/pbc/tools/pbc.py`, `get_coulG` ignores shifts when
$\sum_i |k_i|\le 10^{-9}$. Passing `Gv=G+q` and `k=0` retains tiny
shifts. The generator checks both call forms above that threshold,
with `dimension=3`, `exx=False`, `omega=0` and `wrap_around=False`.
The raw Γ diagonal records the omitted mode as zero and the separate
head as JSON null. The finite head multiplies the response in
`pyscf/pbc/gw/krgw_ac.py` (`get_sigma`, dielectric head, Eq. 47 of
[Zhu and Chan](https://doi.org/10.1021/acs.jctc.0c00704)).

The replay compares each regular entry and each finite head with
relative tolerance 2e-13 and absolute tolerance 2e-14 Ha·bohr³.
Axial and oblique transfers down to 1e-12 inverse bohr test the pole
coefficient to 5e-14 absolute in atomic units. For $t=|q|/|G|<1$,
the triangle inequality gives
$|v_G(q)/v_G(0)-1|\le (2t+t^2)/(1-t)^2$.
The regression allows another 2e-13 for roundoff. Two controls require
the same comparison to reject a zeroed finite head and Γ regular
entries substituted at a resolved oblique shift.

At both range limits, the tests use the first 100 decimal places of
$\pi$ to bound it independently of the series. Exact fractions of the
input components determine which side of each midpoint the quotient
lies on. Stepping the last component of $G$ toward zero crosses each
boundary. The first valid result must equal the largest finite float64
or the smallest positive subnormal, respectively for overflow and
rounding to zero.
