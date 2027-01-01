# Matrix-free TDA action for complex orbitals

This CPU research example applies the static closed-shell Bethe–Salpeter
Hamiltonian to trial amplitudes in a finite orthonormal site model. It takes
the screened interaction as input. It does not compute screening, solve for
excitations, sample crystal momenta or include the antiresonant block.

## Run from the worktree root

The example uses three complex trial columns and prints their output shape
and the first complex component in Hartree.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/bse-matrix-free "$py" -B - <<'PY'
from bse_dense_pin import complex_case
from tda_action import tda_action

occupied, empty, gaps, bare, screened, x = complex_case()
y = tda_action(occupied, empty, gaps, bare, screened, x, spin="singlet", block=3)
print(y.shape, y[0, 0])
PY
PYTHONPATH="$PWD" "$py" -B qc_research/bse-matrix-free/bse_dense_pin.py
bash qc_research/check.sh bse-matrix-free
```

## Inputs and action

Supply finite occupied and empty orbital columns $O[G,o]$ and $E[G,v]$.
The caller supplies mutually orthonormal columns with $o+v\le G$.
The action checks dimensions and finiteness and assumes orthonormality.
Use positive real gaps $\Delta[o,v]$ and exactly symmetric real site matrices
$V[G,G]$ (bare) and $W[G,G]$ (screened), all in Hartree. Trial amplitudes
have shape $(ov,)$ or $(ov,R)$ with zero-based $p=iv+a$ and $a$ fastest.
The result is complex128 in Hartree and keeps the input shape. Choose
`spin="singlet"` for $s=2$ or `spin="triplet"` for $s=0$.
The positive integer `block` defaults to 64 site rows.

For each trial column, form the electron–hole amplitude and its contact value

$$
T_{gh}=\sum_{ia} E_{ga}X_{ia}O_{hi}^*,\qquad c_g=T_{gg}.
$$

Project the screened amplitude and the bare contact field back to transitions

$$
Y_{ia}=\Delta_{ia}X_{ia}
-\sum_{gh}E_{ga}^*W_{gh}T_{gh}O_{hi}
+s\sum_g E_{ga}^*O_{gi}(Vc)_g .
$$

Substituting $T$ gives the dense kernel below. The CPU packs trials as
$(R,o,v)$ and forms $B=\min(G,\mathrm{block})$ electron rows at a time.
It saves the diagonal before weighting each tile by $W$ in place.
Triplets omit the contact calculation. For singlets, each projection
step multiplies only the current rows of $V$ by the contact columns.
Packing strided rows or promoting them to complex values therefore needs
at most $O(BG)$ extra storage.

The action costs $O(RG o v + RG^2 o)$ operations. With native float64
site arrays already supplied, working storage is
$O(G(o+v)+Rov+RBG)$ including the output. Converting other interaction
formats can require an extra $O(G^2)$ copy. No transition matrix or
four-index orbital integral tensor is stored by the action.

## Independent checks

The offline pin uses thin complex QR on seven sites, two occupied and three
empty orbitals, distinct gaps and $0<W<V$ in the positive definite order.
For $\Phi_{ia}(g,h)=E_{ga}O_{hi}^*$ it sums each ordered pair explicitly

$$
H_{pq}=\delta_{pq}\Delta_p
-\sum_{gh}\Phi_p(g,h)^* W_{gh}\Phi_q(g,h)
+s\sum_{gh}\Phi_p(g,g)^* V_{gh}\Phi_q(h,h).
$$

It checks Hermiticity before multiplying by the probes and emits one JSON
line with real and imaginary parts. The pin never imports the CPU action.
The real convention comes from [solve](../fixtures/bse/bse.py) and
[operator](../fixtures/bse/iterative.py). For the
[two-level fixture](../fixtures/bse/test_bse.py), diagonalize
$M=((0.2,0.1),(0.1,0.3))=U\,\mathrm{diag}(d)U^T$. Taking
$[O\ E]=U^T$, $V=dd^T$ and $W=V/1.08$ recovers
$0.5-0.06/1.08+0.01s$ Ha to $10^{-13}$ Ha.

The tests check every basis column, separate and batched probes, block
sizes 1, 3, 7 and 8, and the gap-only limit. A 512-site singlet with a
reversed identity interaction and four-row tiles checks the analytic
action and requires peak traced allocations below one full matrix.
Rephasing orbitals by
$\theta$ must send both $X$ and $Y$ to $D^\dagger X$ and $D^\dagger Y$,
where $D_{ia,ia}=\exp(i(\theta_a-\theta_i))$. The complex action and
Hermiticity checks use absolute tolerance $10^{-12}$ Ha, zero relative
tolerance and reject NaNs. Conjugating both orbital arrays at fixed probes
must fail the same comparison with finite error above $10^{-6}$ Ha.
