# Opposite-spin UMP2 with unequal occupations

`ump2.opposite_spin_energy(eps_alpha, eps_beta, nocc_alpha, nocc_beta, ovov)`
returns the unscaled opposite-spin correlation energy in Hartree as a Python
float. This research example runs on the CPU with NumPy in FP64. Supply a
converged real canonical UHF reference in the molecular orbital basis. The
function covers the mixed-spin contraction only. It excludes SCF, integral
transformation, same-spin correlation, spin scaling and total energies.

## Run the water cation

From the worktree root, use the interpreter selected by the research runner.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/mp2-unrestricted "$py" -B - <<'PY'
import json
from pathlib import Path
from ump2 import opposite_spin_energy

p = json.loads(Path("qc_research/mp2-unrestricted/h2o_plus.json").read_text())
print(opposite_spin_energy(*p["eps_Ha"], *p["nocc"], p["ovOV_Ha"]))
PY
bash qc_research/check.sh mp2-unrestricted
```

The expected result is approximately −0.0260302031176 Ha. Each finite real
orbital energy vector starts with its occupied orbitals. Each integer count
must leave at least one occupied and one virtual orbital, with every virtual
energy above all occupied energies of that spin. Pass the finite real
chemist's integrals in axis order `(i,a,J,B)` with shape
`(nocc_alpha, nvir_alpha, nocc_beta, nvir_beta)`. Energies and integrals are in
Hartree. The two virtual sizes follow independently from the vector lengths.

## Contraction

Let $G_{iaJB}=(i_\alpha a_\alpha|J_\beta B_\beta)$ and
$d^\sigma_{ia}=\epsilon^\sigma_i-\epsilon^\sigma_{o_\sigma+a}$, where
$o_\sigma$ is the occupied count and $a$ a zero-based virtual index. Then

$$
E^{(2)}_{\mathrm{OS}} =
\sum_{iaJB} \frac{G_{iaJB}^2}{d^\alpha_{ia}+d^\beta_{JB}} .
$$

Spin orthogonality removes exchange between the two spins. The four
equivalent spin-orbital orderings cancel the factor of one quarter, so each
mixed excitation enters once. The result is nonpositive for positive gaps.

The CPU loop streams one occupied α slice at a time with B contiguous.
It broadcasts the two gap tables into a reusable buffer, overwrites the
denominators with amplitudes and contracts with the original slice.
For $N=o_\alpha v_\alpha o_\beta v_\beta$ excitations the work is $O(N)$.
Scratch space is $O(o_\alpha v_\alpha+o_\beta v_\beta+v_\alpha o_\beta v_\beta)$
for a C-contiguous FP64 block. Converting other layouts or types can copy
the block.

## Reference and checks

[The pin](h2o_plus.json) records the geometry from
[water_frame](../../python/tests/test_hf_bindings.py) in Å with charge +1,
spin $N_\alpha-N_\beta=1$ and Cartesian STO-3G. The offline PySCF 2.15.1
calculation converged UHF from MINAO with tolerance 1e-12 and a 200-cycle
limit. It used all electrons, with five α and four β occupied orbitals
and two α and three β virtual orbitals.

To reproduce the external record manually, pass its `molecule` fields to
`gto.M`, run `hf = scf.UHF(mol).run(init_guess="minao", conv_tol=1e-12, max_cycle=200)`
and check `hf.converged`. Use `u = mp.UMP2(hf, frozen=None)`, `eris = u.ao2mo()`
and `u.kernel(eris=eris, with_t2=False)`. Save `hf.mo_energy`, the counts
from `u.get_nocc()`, `eris.ovOV.reshape(5, 2, 4, 3)` and `float(u.e_corr_os)`
together in the pin's JSON format. The relevant PySCF routines are
`scf/uhf.py` (`get_occ`, `get_veff`), `ao2mo/incore.py` (`general`, `half_e1`)
and `mp/ump2.py` (`_make_eris` and the mixed term in `kernel`, lines 79–89).
The tests use the stored record and require no PySCF installation.

[pin.py](pin.py) reads one such record on stdin and emits it only after a
dense check. It enumerates determinants in order $(i,J,a,B)$, constructs
the diagonal excitation costs $D_{kk}=\epsilon_a-\epsilon_i+\epsilon_B-\epsilon_J$
and sets $g_k=G_{iaJB}$. Summing all four signed energies with `math.fsum`
avoids rounding the occupied and virtual sums separately when the gap is small.
First-order perturbation theory gives $Dx=-g$. The second-order energy
$g^T x$ checks the same observable independently. The general dense solve
takes $O(N^3)$ work and $O(N^2)$ memory, suitable only for small pins.

```bash
source <(grep '^py=' qc_research/check.sh)
d=qc_research/mp2-unrestricted
"$py" -B "$d/pin.py" < "$d/h2o_plus.json" | cmp - "$d/h2o_plus.json"
```

The CPU result, dense solve and spin-interchanged result must agree with
PySCF within 1e-12 Ha absolute. For a single coupled excitation with a gap
near 3e-7 Ha, both methods must match the exact rational calculation on the
input floats within the same tolerance. A second single excitation checks
$-0.75^2/(3+7)$ Ha within 1e-14 Ha absolute. Both tolerances have zero
relative allowance. The negative control zeros the fifth occupied α slice
without changing any dimensions. It must fail the same pin comparison and
miss by more than 100 times its tolerance.
