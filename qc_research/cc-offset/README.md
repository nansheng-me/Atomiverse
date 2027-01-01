# Common interaction offsets for one electron pair

This CPU research example tests how a constant two-electron potential changes
the energy of an isolated pair. Use Bash from the repository root with the
local research environment. The last two commands print the independent pins
as JSON Lines and run the scoped tests.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/cc-offset "$py" -B - <<'PY'
from pair import solve

for s in (0.0, 0.5):
    state = solve(-0.75, 0.25, 0.5 + s, 0.75 + s, 0.1875)
    print(s, state.total, state.correlation, state.t)
PY
"$py" -B qc_research/cc-offset/pin.py
bash qc_research/check.sh cc-offset
```

## Paired sector and projected equations

Use two real orthonormal spatial orbitals. In the ordered determinants
$|i^2\rangle, |a^2\rangle$ each pair has its alpha creation operator first.
Singles decouple. The one-body matrix is diagonal and the paired block has
diagonal entries $A=2h_i+U_i$, $B=2h_a+U_a$ and transfer $g=(ia|ia)$.
Adding $s\delta_{pq}\delta_{rs}$ to chemist's integrals $(pq|rs)$
raises both diagonal entries by $s$ and leaves $g$ fixed. Thus
$H_s=H_0+sI$ in this sector.

Pass the actual shifted interactions to `solve(h_i, h_a, u_i, u_a, g)`
in Hartree. Its immutable result contains `reference`, `total`, `correlation`
in Hartree and dimensionless `t`. Inputs must be finite with positive diagonal
gap $\Delta=B-A$. The calculation raises `ValueError` for invalid inputs
or unrepresentable intermediate denominators or energies. Use ordinary
molecular energy scales. Extreme offsets can round away the interaction
difference before the solver receives it.

With $T=t|a^2\rangle\langle i^2|$, $T^2=0$. Projecting the first column of
$(I-T)H_s(I+T)$ gives the total energy $A+s+gt$ and residual
$R=g+\Delta t-gt^2$. For $R=0$ the lower root is

$$
t=\frac{-g}{\Delta/2+\operatorname{hypot}(\Delta/2,g)},\qquad
\Delta=2(h_a-h_i)+(U_a-U_i).
$$

The solver sums the signed terms of $\Delta$ together with `math.fsum`.
Rounding the orbital and interaction differences separately can erase a
small positive gap when the two contributions nearly cancel.
The rationalized root handles zero transfer. Computing $E_{\rm corr}=gt$
directly retains weak correlation even when subtracting two absolute
energies would lose it. Each solve uses constant work and storage. This
model allows signed transfers and tests only the paired sector. It makes
no claim about a general molecular CCSD calculation or GPU execution.

## Independent checks

[pin.py](pin.py) constructs all shifted $2\times2$ matrices in float64.
One call to `numpy.linalg.eigh` gives the lowest eigenvalue $\lambda$ and its
eigenvector $c$ for each block. The pin uses the first diagonal element for
the reference, $\lambda$ for the total, their difference for correlation and
$c_1/c_0$ for the amplitude, independent of eigenvector sign. Work and
storage are linear in the number of blocks. The analytic cross-check is
$\lambda=(A+B)/2+s-\operatorname{hypot}((B-A)/2,g)$.

For the determinant convention see PySCF 2.15.1
`pyscf/fci/direct_spin1.py` (`make_hdiag`, `pspace`) and
`pyscf/lib/mcscf/fci_contract.c` (`FCIpspace_h0tril_uhf`, opposite-spin
double substitution). In `pyscf/cc/rccsd.py`, `energy` reduces to $gt$
with zero singles and one occupied and one empty orbital. The pin runs
independently of PySCF and the CC solver.

The offset sweep uses $(h_i,h_a,U_i,U_a)=(-0.75,0.25,0.5,0.75)$ Ha,
$g=0,\pm0.1875$ Ha and $s=0,\pm0.5,\pm8$ Ha. Both absolute energies
must shift by $s$. Correlation and amplitude must stay fixed. Absolute
tolerances are $10^{-12}$ Ha for energies, differences and residual,
and $10^{-12}$ for the amplitude, with zero relative tolerance. A separate
weak-transfer test at $g=2^{-30}$ Ha checks the leading term $-g^2/\Delta$
to one floating-point spacing.

Two additional unshifted pins use $h_i=-0.75$, $U_i=1.5$, $U_a=0.25$
and $g=10^{-6}$ Ha. With $h_a=-0.125+2^{-54}$ or $-0.1249995$ Ha,
$A=0$ and $B$ gives the small positive gap directly. Both amplitudes
must agree with the dense eigenvectors to the same absolute tolerance.

The negative control adds $0.5$ Ha to $U_a$ alone at $g=0.1875$ Ha.
This changes the gap. The test requires a correlation change above
$10^{-6}$ Ha and requires the common-shift assertion to fail.
