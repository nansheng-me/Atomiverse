# Frozen-core CASCI under active orbital rotation

This CPU research check follows the lowest energy of one alpha and one beta
electron when the active spatial orbitals change basis. Water in STO-3G has
seven RHF orbitals here. The first four are doubly occupied, the next two are
active and the last stays empty. At the pinned geometry the total energy is
−74.96427167302296 Ha in each of the three bases.

## Run from the worktree root

```bash
bash qc_research/check.sh cas-rotation
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/cas-rotation "$py" -B - <<'PY'
import json
from pathlib import Path
from cas_rotation import solve

pin = json.loads(Path("qc_research/cas-rotation/oracle.json").read_text())
rotations = [case["u"] for case in pin["cases"]]
r = solve(pin["h"], pin["g"], pin["enuc"], pin["ncore"], rotations)
print("Core shift (Ha)", r.core)
print("Active energies (Ha)", r.active)
print("Total energies (Ha)", r.total)
PY
```

Supply real finite integrals in Hartree for the retained orthonormal orbitals
(core first, then active). For $c$ core and $n$ active orbitals,
$m=c+n$. Use a square $m\times m$ one-body matrix, a rank-four
$m^4$ Coulomb tensor in chemists' order, scalar nuclear repulsion and a
nonempty batch of $n\times n$ rotations. The solver uses float64 and
requires $U^T U=I$ to absolute tolerance $10^{-12}$. The result has one
common core shift. Its other fields have the rotation index first, including
the transformed integrals `f`, `g` and the active `hamiltonian`.

## Calculation

For core indices $i,j$ and active indices $p,q,r,s$, contract once in
the unrotated MO basis. The shift includes nuclear repulsion exactly once.

$$
E_c=E_{\rm nuc}+2\sum_i h_{ii}
  +\sum_{ij}\left[2(ii|jj)-(ij|ji)\right],\qquad
f_{pr}=h_{pr}+\sum_i\left[2(pr|ii)-(pi|ir)\right].
$$

For $A'=AU$, use $f'=U^T f U$ and contract one copy of $U$ into
each index of the active Coulomb tensor. In the complete product basis
$p_\alpha q_\beta$, opposite spins give zero interelectron exchange.
The matrix and energies are

$$
H'_{pq,rs}=f'_{pr}\delta_{qs}+\delta_{pr} f'_{qs}+(pr|qs)',\qquad
E_{\rm active}=\lambda_{\min}(H'),\qquad E_{\rm total}=E_c+E_{\rm active}.
$$

The product basis transforms by $W=U\otimes U$, so
$H'=W^T H W$ preserves the spectrum. The fixed core leaves $E_c$
unchanged. The core contractions cost $O(c^2+cn^2)$. The solver contracts
one orbital index at a time for every batch size. Each rotation costs
$O(n^5)$ for the four-index transform and $O(n^6)$ for dense
diagonalization. Storage for $b$ rotations is $O(m^4+bn^4)$.
This model covers small, real, fixed-orbital, two-electron active spaces.
It does not optimize orbitals, mix core or external orbitals into the active
space, or select a specific total spin within the zero spin-projection sector.

## Independent reference and failure checks

[pin.py](pin.py) generated [oracle.json](oracle.json) with PySCF 2.15.1.
It uses the neutral singlet [water geometry](../../python/tests/test_hf_bindings.py#L378)
in Å, with symmetry disabled. One converged RHF calculation supplies the
orbitals. The script retains the unrotated MO integrals using
`ao2mo/__init__.py:full` and `ao2mo/addons.py:restore`. It uses the identity
and two proper rotations with first columns (3/5, 4/5) and (12/13, −5/13).
For each basis it checks overlap orthonormality and fixed outer columns,
then records the result of a fresh unseeded CASCI calculation with
canonicalization off. RHF and CI convergence tolerances are both 1e−12.

In `mcscf/casci.py`, `get_h1eff` uses the AO core density
$P=2C_c C_c^T$ and potential $V=J[P]-K[P]/2$. It returns the active
projection of $h+V$ and $E_{\rm nuc}+\mathrm{Tr}(Ph)+\mathrm{Tr}(PV)/2$.
`get_h2eff` supplies the active Coulomb integrals. The spin-resolved solver
in `fci/direct_spin1.py` uses `make_hdiag`, `pspace` and `eig` for the
four-determinant problem. `CASCI.kernel` reports the total and active
energies. The script checks their difference against the core shift.

To regenerate a record for review in an assigned scratch directory, run
the following in Bash with `TMPDIR` already set. Normal tests only read the pin.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
mkdir -p "${TMPDIR:?Set TMPDIR to the assigned scratch directory}"
"$py" -B qc_research/cas-rotation/pin.py > "$TMPDIR/oracle.json"
"$py" -B -m json.tool "$TMPDIR/oracle.json"
```

All comparisons use absolute tolerances. Both rotations must change at least
one element of the one-body block by more than 1e−6 Ha. The tests compare
both active tensors, Hamiltonian symmetry and the product-basis transformation
to 1e−11 Ha. Each energy must match its pin within 1e−10 Ha and drift by
at most 1e−11 Ha from identity in both calculations. Pairing rotated one-body
integrals with unrotated repulsion must fail the energy check by more than
1e−6 Ha. Omitting the core shift preserves invariance but fails the absolute
total-energy check.
