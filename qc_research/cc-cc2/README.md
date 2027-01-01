# One restricted CC2 singles update

`singles_update(eps, eri, t1, t2)` returns the full dimensionless, unmixed
Jacobi iterate `t1new[i,a]` as a new float64 array on the CPU. It uses both
**old** amplitudes. The CC2 approximation first changes the doubles equation,
so at fixed input the singles projection agrees with restricted CCSD.
This example computes no new doubles, energies, damping or convergence loop.

From the repository root, run the five-orbital example and its checks.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/cc-cc2 "$py" -B - <<'PY'
from cc2 import singles_update
from pin import deck

eps, eri, t1, t2 = deck()
print(singles_update(eps, eri, t1, t2))
PY
"$py" -B qc_research/cc-cc2/pin.py
bash qc_research/check.sh cc-cc2
```

## Input convention

Use finite real orthonormal spatial orbitals with a closed shell, occupied
orbitals first. The canonical Fock matrix is diagonal with entries `eps[n]`
in Hartree and zero level shift. For `o` occupied and `v` virtual orbitals,
both nonempty, `n = o + v`. Indices i, j, k, l are occupied and a, b, c, d
are virtual. Virtual indices start at zero in the amplitudes and at o in
the full integrals.

- `eri[n,n,n,n]` holds chemists' $g_{pqrs}=(pq|rs)$ in Hartree. Interchanging
  either pair internally or exchanging the two pairs preserves the value.
- `t1[o,v]` and `t2[o,o,v,v]` are dimensionless. Write $t_{ia}$ and $u_{ijab}$,
  with $u_{ijab}=u_{jiba}$. Swapping only a and b can change the result.
- Symmetry checks use absolute tolerance $10^{-12}$ in each tensor's units.
  Every $D_{ia}=\epsilon_i-\epsilon_a$ must be negative. Invalid inputs raise
  `ValueError`. There is no regularization for small gaps.

## Contractions

Following Hirata et al., J. Chem. Phys. **120**, 2581 (2004), Eqs. 35 and
37–39, remove the bare diagonal terms before dividing by the gap.
Sum repeated internal indices. The bare occupied–virtual Fock block vanishes,
but the correlated block $B$ generally survives.

$$
\begin{aligned}
\tau_{ikcd}&=u_{ikcd}+t_{ic}t_{kd}, &
G_{kcld}&=2g_{kcld}-g_{kdlc},\\
O_{ki}&=G_{kcld}\tau_{ilcd}, &
V_{ac}&=-G_{kcld}\tau_{klad}, &
B_{kc}&=G_{kcld}t_{ld}.
\end{aligned}
$$

$$
\begin{aligned}
N_{ia}={}&V_{ac}t_{ic}-O_{ki}t_{ka}
+B_{kc}(2u_{kica}-u_{ikca}+t_{ic}t_{ka})\\
&+(2g_{kcai}-g_{kiac})t_{kc}\\
&+(2g_{kdac}-g_{kcad})\tau_{ikcd}
-(2g_{lcki}-g_{kcli})\tau_{klac},\\
t^{\rm new}_{ia}={}&N_{ia}/D_{ia}.
\end{aligned}
$$

The last two contractions exchange dummy indices on the contiguous $\tau$
tensor. Combining direct and exchange weights there lets each integral
block enter one optimized contraction. The arithmetic costs
$O(o^2v^3+o^3v^2)$ plus $O(n^4)$ to check the dense input. The full ERI
array alone requires $8n^4$ bytes in float64.

For a same-input reference see PySCF 2.15.1, `pyscf/cc/rccsd.py`,
`update_amps(...)[0]` with `cc2=True`, and `pyscf/cc/rintermediates.py`,
`cc_Foo`, `cc_Fvv` and `cc_Fov`. The local numerical pin uses a separate
determinant calculation and requires only NumPy.

## Reproducing the pin

The command above for `pin.py` prints the six entries as JSON under
`t1new`. The model `separable-2o3v-exchange` uses the matrix, orbital
energies and singles from `UpdateContractsCC2SinglesAndDoubles` in
`tests/cpu/scf/test_ccsd_spatial.cpp`. Set $g_{pqrs}=M_{pq}M_{rs}$ with

```text
M   = [[2,1,3,0,4], [1,3,0,2,1], [3,0,1,2,0], [0,2,2,4,3], [4,1,0,3,5]]
eps = [-2,-1,1,2,3]
t1  = [[0.25,0,-0.5], [0,0.5,0.25]]
```

The only nonzero doubles are $u_{0101}=u_{1010}=1/8$ and
$u_{0110}=u_{1001}=-1/16$ with zero-based indices.

In the sector with o electrons of each spin, construct the signed
$E_{pq}=\sum_\sigma a^\dagger_{p\sigma}a_{q\sigma}$ matrices with alpha
orbitals before beta. Recover the one-body operator so that the reference
Fock matrix has exactly the input energies.

$$
\begin{aligned}
h_{pq}&=\delta_{pq}\epsilon_p-\sum_i[2g_{pqii}-g_{piiq}],\\
H&=\sum_{pq}h_{pq}E_{pq}
+\tfrac12\sum_{pqrs}g_{pqrs}(E_{pq}E_{rs}-\delta_{qr}E_{ps}),\\
T&=\sum_{ia}t_{ia}E_{ai}+\tfrac12\sum_{ijab}u_{ijab}E_{ai}E_{bj}.
\end{aligned}
$$

Each factor of $T$ raises excitation rank, so the exponential series ends
by degree $2\min(o,v)$. For the closed-shell determinant $\Phi$ the two
spin projections coincide. Their average gives
$R_{ia}=\tfrac12(E_{ai}\Phi)^T e^{-T}He^T\Phi=N_{ia}-D_{ia}t_{ia}$.
Thus the oracle returns $t+R/D$. Its dense matrices have dimension
$\binom{n}{o}^2$ (100 here), limiting it to tiny systems.
The oracle converts real inputs to float64 before forming the Fock correction
and orbital gaps. This avoids rounding the Coulomb–exchange difference in
float32 and prevents unsigned integer wraparound in energy differences.

The tests check every finite entry against the stored pin at absolute
tolerance $10^{-12}$ and zero relative tolerance. The negative control
swaps only the candidate's virtual doubles indices. It must keep the
shape and finiteness, miss by more than $10^{-8}$ in at least one entry
and fail the same comparison. A second integral factor tests nonseparable
data. With only $t_{00}=1$ nonzero the analytic numerator is 4 Hartree,
giving $-4/3$. With zero amplitudes all singles stay zero.
