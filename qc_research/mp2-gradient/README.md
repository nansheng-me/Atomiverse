# MP2 correlation gradient on CPU

This offline research example checks the signed Cartesian derivative
$\partial E_{\rm corr}/\partial R$ in Ha/Bohr. Each row belongs to one atom
in input order and the columns are $x,y,z$. A force would reverse the sign.
This check exercises a dense Python reference and PySCF. It makes no claim
about Atomiverse bindings or device execution.

## Run from the worktree root

Use the local environment selected by the research runner. The recorded pins
use PySCF 2.15.1. The test needs NumPy and PySCF even when the pins exist.
Set `TMPDIR` to the assigned scratch directory before running these commands.

```bash
set -euo pipefail
export TMPDIR="${TMPDIR:?Set TMPDIR to the assigned scratch directory}"
mkdir -p "$TMPDIR"
export PYSCF_TMPDIR="$TMPDIR" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
bash qc_research/check.sh mp2-gradient
```

In the same shell, print the extrapolated water gradient using only the
geometry from the first record.

```bash
PYTHONPATH=qc_research/mp2-gradient "$py" -B - <<'PY'
import json
from pathlib import Path
from pyscf import gto
from gradient import correlation_gradient

row = json.loads(Path("qc_research/mp2-gradient/oracle.jsonl").read_text().splitlines()[0])
mol = gto.M(atom=list(zip(row["atoms"], row["coords"], strict=True)),
            unit="Bohr", basis="sto-3g", cart=True, symmetry=False, verbose=0)
print(correlation_gradient(mol).extrapolated)
PY
```

`correlation_gradient(mol, h=0.002, energy=correlation_energy)` accepts a
callable taking a PySCF molecule and returning its relaxed correlation energy
in Ha. Its result contains `energies` indexed by step $(h,h/2)$, sign $(-,+)$,
atom and axis, plus `coarse`, `fine` and `extrapolated` gradient arrays.
Choose a finite positive $h$ in Bohr. Before the first energy evaluation,
the function checks that $x-h < x-h/2 < x < x+h/2 < x+h$ holds with finite
values for every Cartesian coordinate. Rounding that merges any two points
or overflow raises `ValueError`. Distinct points alone cannot prevent loss
of precision when subtracting nearly equal energies.

## Independent calculation

Both paths use PySCF for AO integrals and canonical RHF (FP64, energy
tolerance $10^{-13}$ Ha, orbital gradient tolerance $10^{-10}$). The dense
path in [gradient.py](gradient.py) uses neither MP2 nor gradient routines
from PySCF. Each displacement gets a fresh RHF solve, so changes in the
orbitals enter the derivative. A failed SCF or nonpositive excitation gap
stops the calculation.

For real orbitals, four successive contractions of the full AO tensor yield
$g_{iajb}=(ia|jb)$. Transform the smaller orbital space on both electron
pairs first, using symmetry within each pair. Define
$\Delta_{ijab}=\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b$. Summing unique
occupied and virtual spin pairs removes the four permutations in the
ordered spin sum with weight $1/4$. Opposite spins are ordered alpha first.
Equal spins have two choices and require antisymmetrization. This gives

$$
E_{\rm corr}=\sum_{ijab}\frac{g_{iajb}^2}{\Delta_{ijab}}
+2\sum_{i<j,\ a<b}\frac{(g_{iajb}-g_{ibja})^2}{\Delta_{ijab}}.
$$

The result equals the restricted sum of $g_{iajb}(2g_{iajb}-g_{ibja})/\Delta_{ijab}$
by exchanging $a,b$ in the square. Each energy costs one RHF solve plus
$O(N^5)$ transformation time and $O(N^4)$ storage for $N$ AOs. The spin
sum takes $O(o^2v^2)$ time for $o$ occupied and $v$ virtual orbitals and
uses spatial integrals only. A molecule of $A$ atoms requires $12A$
energies, evaluated once each.

For each component, $D(s)=[E(R+s)-E(R-s)]/(2s)=G+c s^2+O(s^4)$.
Combining the two steps gives $G_4=[4D(h/2)-D(h)]/3$ with fourth-order
truncation error for a smooth state. The check assumes a stable closed-shell
solution across displacements. Near degeneracies or changes in occupation
can invalidate the extrapolation.

## Reference and limits

[pin.py](pin.py) calls PySCF 2.15.1 (`scf/hf.py` kernel, `mp/mp2.py`
kernel and `RMP2.ao2mo`). Only the central solve retains doubles.
In `grad/mp2.py`, `grad_elec` and `_response_dm1` use a coupled-perturbed
HF response (`scf/cphf.py`, `solve_nos1`). Subtracting the RHF total
gradient from the MP2 total on the same reference cancels nuclear repulsion
and the HF contribution (both `Gradients.kernel` methods in `grad/rhf.py`
and `grad/mp2.py`). The displaced pins are direct `e_corr` values.
The spin normalization follows `mp/gmp2.py`, `kernel`.

The two neutral singlet cases use Cartesian STO-3G, all electrons, symmetry
off, no fitting, and unscaled spins. The first uses
[water_frame](../../python/tests/test_hf_bindings.py#L378) in Å. In the
second, the first hydrogen moves by $(0.10,0.04,-0.03)$ Bohr. All 36
signed displacements per case must be present exactly once. Checks use
absolute tolerances, zero relative tolerance and finite values only.

| Comparison | Maximum absolute error allowed |
| --- | --- |
| Displaced correlation energies | 1e-10 Ha |
| $D(0.002)$ against analytic | 2e-6 Ha/Bohr |
| $D(0.001)$ against analytic | 6e-7 Ha/Bohr |
| Difference between steps | 2e-6 Ha/Bohr |
| $G_4$ against analytic | 3e-7 Ha/Bohr |

The negative control substitutes the distorted molecule's total MP2
gradient and requires the same $G_4$ assertion to fail. PySCF can warn
that its response residual exceeds 1e-9 during pin generation. Diagnostics
go to stderr. Check the independent derivatives before accepting regenerated
pins. The response residual and the gradient error are different quantities.

To regenerate [oracle.jsonl](oracle.jsonl) offline in the same shell, run

```bash
"$py" -B qc_research/mp2-gradient/pin.py > "$TMPDIR/oracle.jsonl"
test "$(wc -l < "$TMPDIR/oracle.jsonl")" -eq 2
cp "$TMPDIR/oracle.jsonl" qc_research/mp2-gradient/oracle.jsonl
bash qc_research/check.sh mp2-gradient
```
