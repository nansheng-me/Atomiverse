# How the dipole origin affects a stretch derivative

A fixed shift changes an ion's dipole but leaves its derivative unchanged.
An origin that moves during a stretch can change the derivative itself.
This CPU check compares signed Cartesian components before squaring them
for an IR strength.

## Run offline

From the checkout root in the supplied environment, run

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-spec-ir-origin/pin.py
bash qc_research/check.sh r98-spec-ir-origin
```

The first command after setup prints one JSON object with exact rational
components. The two tests use the values under `by_charge_e` as fixed
expectations and evaluate the dipoles independently.

## Model and exact result

Let $s$ be the change in bond length in bohr and $u=(2,-1,2)/3$.
Two unit nuclear charges sit at $R_1=-2(2+s)u/3$ and $R_2=(2+s)u/3$.
These displacements keep the center of mass fixed for masses in the ratio
$1:2$. A normalized spherical Gaussian on site 1 carries $2-Q$ electrons.
Its first moment about that site vanishes by parity, so the effective site
charges in units of $e$ are $(Q-1,1)$.

For total charge $Q$ conserved along the stretch, even if the density
redistributes, $\mu(O,s)=\mu(0,s)-QO(s)$ and $g(O)=d\mu/ds=g(0)-QO'$.
For this rigid density, [pin.py](pin.py) computes
$g(O)=\sum_i q_i(R_i'-O')$ with rational arithmetic. The midpoint moves
with derivative $-u/6$.

| Charge | Origin at zero | Constant $(1,-2,1/2)$ bohr | Moving midpoint | Midpoint minus zero |
| --- | --- | --- | --- | --- |
| Neutral | $u$ | $u$ | $u$ | $0$ |
| Ion $+1$ | $u/3$ | $u/3$ | $u/2$ | $+u/6$ |

All gradients are in $e$. Freezing the midpoint at its equilibrium value
$-u/3$ bohr must recover the fixed-origin ion gradient. Its distance from
the moving prediction must exceed $0.1\,e$, as must the measured change
between the moving and zero origins.

## Independent numerical check

[test_ir_origin.py](test_ir_origin.py) uses PySCF 2.15.1
(`pyscf/gto/mole.py`, `M` and `Mole.intor_symmetric`, and
`pyscf/scf/hf.py`, `dip_moment`). Each H center has one normalized s
primitive with exponent 1 in atomic units. For each charge the density
$D=\mathrm{diag}(2-Q,0)$ is reused at $s=\pm h$, with $h=0.001$ bohr.
Each geometry is built once. PySCF evaluates all three position matrices
at each origin and subtracts their contractions with $D$ from the shifted
nuclear moment. The midpoint is recomputed from each geometry.

The tests check $\mathrm{Tr}(DS)=2-Q$ within $10^{-12}$ electrons and
the constant dipole shift $-QO$ within $10^{-12}\,e\,\mathrm{bohr}$ at
each geometry. Central differences of the raw dipoles use zero relative
tolerance and $10^{-10}\,e$ absolute tolerance per component. The dipoles
are linear in $s$, so this allowance covers float64 cancellation amplified
by division by $2h$.

The exact sum takes constant work for two sites. For $n$ basis functions
the dense dipole contractions take $O(n^2)$ work and storage per origin,
with $n=2$ here. This prescribed density isolates the origin convention.
It omits self-consistent electronic response, normal-mode mass weighting
and conversion to spectral intensities.
