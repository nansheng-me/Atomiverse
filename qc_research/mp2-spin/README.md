# Canonical MP2 spin components

`spin_energies(eps, ovov)` returns the unscaled correlation energies
`(opposite_spin, same_spin)` in Hartree (Ha). Their sum is the MP2
correlation energy. Run this NumPy CPU example from the worktree root.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/mp2-spin "$py" -B - <<'PY'
import json
from pathlib import Path
from mp2_spin import spin_energies

water = json.loads(Path("qc_research/mp2-spin/water.json").read_text())
os_ha, ss_ha = spin_energies(water["eps_Ha"], water["ovov_Ha"])
print(f"OS {os_ha:.12f} Ha, SS {ss_ha:.12f} Ha")
PY
bash qc_research/check.sh mp2-spin
```

Expect OS −0.033515820085 Ha and SS −0.002029831562 Ha. The inputs are
real canonical closed-shell RHF spatial orbital energies (occupied first)
and Coulomb integrals in chemist's order `ovov[i,a,j,b] = (ia|jb)`, both
in Ha. The shape `(o,v,o,v)` determines both orbital counts. Each space
must be nonempty, all entries finite and every virtual energy above
every occupied energy. The caller supplies consistent orbitals and
integrals with Coulomb symmetry. This CPU calculation starts after the
orbital transformation and includes every supplied occupied orbital.
It excludes spin scaling, open shells and noncanonical singles.

## Two ways to count excitations

For a fixed occupied index $i$, let $G=(ia|jb)$, $X=(ib|ja)$,
$d_{ia}=\epsilon_i-\epsilon_a$ and $D=d_{ia}+d_{jb}$. Summing over
all ordered spatial quartets gives

$$
E_{\rm OS}=\sum_{iajb}\frac{G^2}{D},\qquad
E_{\rm SS}=\frac12\sum_{iajb}\frac{(G-X)^2}{D}.
$$

Swapping $a,b$ preserves $D$ and exchanges $G,X$, so the second sum
equals $\sum G(G-X)/D$. Squaring the difference avoids cancellation
between two accumulated energies. The CPU code uses float64, computes
$d$ once and views exchange by swapping the virtual axes of a slice.
Work is $O(o^2v^2)$ with $O(ov^2)$ scratch beyond the input arrays.
No full amplitude tensor is stored.

The independent check in [pin.py](pin.py) labels each spatial orbital
with both spins. For each occupied pair $I<J$ and virtual pair $A<B$ it
adds $M^2/D$ to the channel determined by the occupied spins, where

$$
M=\delta_{s_I s_A}\delta_{s_J s_B}G
 -\delta_{s_I s_B}\delta_{s_J s_A}X.
$$

Each determinant occurs once. Equivalently, in an ordered spin sum
with factor $1/4$, opposite spins give two copies each of $G^2$ and
$X^2$, and equal spins give two copies of $(G-X)^2$. This yields the
spatial sums above. The scalar check converts energies and integrals to
float64 before arithmetic. It uses `math.fsum` on the four signed orbital
energies in each denominator to retain small gaps under a common energy
shift. It also uses `math.fsum` on the stored terms for each channel, so
this reference is intended for small cases.

## Water reference and checks

[water.json](water.json) holds neutral singlet H₂O in STO-3G, with geometry
in Å, five doubly occupied and two virtual orbitals, and the all-electron
PySCF 2.15.1 results. The reference uses `scf/hf.py` RHF,
`mp/__init__.py` MP2 dispatch, `ao2mo/incore.py` general and
`mp/mp2.py` kernel (`e_corr_os`, `e_corr_ss`, `e_corr`).
The ordered spin sum convention appears in `mp/gmp2.py` kernel.

The scoped check recomputes the determinant reference, compares each
channel to it and to the saved values, and checks the sum against
`e_corr` at absolute tolerance $10^{-12}$ Ha. A swapped pair must pass
the total and fail the component check. The same tolerance applies to
the [rank-one example](../../tests/cpu/scf/internal/test_mp2_pack.cpp)
and the one-occupied case. The [published water pins](../../python/tests/test_hf_bindings.py)
in `test_mp2_spin_scaling` use $10^{-8}$ Ha. All relative tolerances are zero.

To reproduce the record manually, set `TMPDIR` to the assigned scratch
directory and run the following offline from the worktree root. The
scoped tests use the saved inputs without loading PySCF. The command
writes a validated record to scratch for inspection.

```bash
set -euo pipefail
mkdir -p "${TMPDIR:?Set TMPDIR to the assigned scratch directory}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B - <<'PY' | "$py" -B qc_research/mp2-spin/pin.py > "$TMPDIR/water.json"
import json, pyscf
from pyscf import ao2mo, gto, mp, scf
atom = 'O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692'
mol = gto.M(atom=atom, basis='sto-3g', unit='Angstrom', verbose=0)
hf = scf.RHF(mol).run(conv_tol=1e-12)
if not hf.converged:
    raise SystemExit('Water RHF failed to converge')
ref = mp.MP2(hf)
ref.kernel(with_t2=False)
o = mol.nelectron // 2
co, cv = hf.mo_coeff[:, :o], hf.mo_coeff[:, o:]
v = cv.shape[1]
g = ao2mo.general(mol.intor('int2e', aosym='s8'), (co,cv,co,cv), compact=False).reshape(o,v,o,v)
print(json.dumps(dict(version=pyscf.__version__, atom_A=atom, basis='sto-3g', conv_tol=hf.conv_tol, eps_Ha=hf.mo_energy.tolist(), ovov_Ha=g.tolist(), os_ss_Ha=[float(ref.e_corr_os),float(ref.e_corr_ss)], corr_Ha=float(ref.e_corr)), allow_nan=False))
PY
```
