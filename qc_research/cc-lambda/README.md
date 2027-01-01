# Coupled-cluster adjoint on a Hubbard dimer

This CPU example checks the real, unpreconditioned Jacobian of the projected
coupled-cluster residual at fixed amplitudes. It tests both actions and
the identity $\lambda^T(Jv)=(J^T\lambda)^T v$ away from convergence.
It covers one α and one β electron on two sites. It does not solve the
Lambda equations, model general molecules or handle complex amplitudes.

## Run from the worktree root

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/cc-lambda/pin.py
PYTHONPATH=qc_research/cc-lambda "$py" -B - <<'PY'
import numpy as np
from cc_lambda import DimerJacobian

op = DimerJacobian([1/8, -1/4, 1/8])
v = np.array([1, -2, 3]) / 4
weights = np.array([-3, 1, 2]) / 4
print(weights @ op.right(v), op.left(weights) @ v)  # 0.8359375 Ha each
PY
bash qc_research/check.sh cc-lambda
```

Use dimensionless amplitudes and probes in the order (α single, β single,
double). Both methods accept a vector of shape `(3,)` or probe columns of
shape `(3, n)` and return float64 values in Hartree with the same shape.
Construct a new operator when the amplitudes or Hamiltonian change.

## Model and actions

Use α creation before β and the determinant order
$|00\rangle,|10\rangle,|01\rangle,|11\rangle$ (reference, A, B, D).
The Hamiltonian diagonal is $(U,\Delta,\Delta,2\Delta+U)$. Determinants
differing in one site index couple by $k$. The remaining entries vanish.
The keyword defaults in Hartree are `hopping=-0.5` for $k$, `delta=0.75`
for the site energy difference and `repulsion=2.0` for $U$.

The excitation $A$ maps the reference to A and B to D. The excitation $B$
maps the reference to B and A to D. Write $X(a,b,d)=aA+bB+dAB$ and
$T=X(t)$. These generators commute and $T^3=0$, so the exact exponentials
are $S_\pm=I\pm T+T^2/2$. Define $\bar H=S_- H S_+$, $g=\bar H e_0$,
and let $P$ select the three excited rows. Differentiating $R=Pg$ gives

$$
Jv=P(\bar H X(v)e_0-X(v)g),\qquad
(J^T\lambda)_j=(\bar H^T w)^T\tau_j e_0-w^T\tau_j g,
$$

where $w=P^T\lambda$ and $\tau=(A,B,AB)$. The second term includes
$g_B v_A+g_A v_B$ in the double row of the right action. Its transpose
contributes to both singles. At $t=0$ the singles residuals still equal
$k$, so the symmetric limit in the tests also sets $k=0$.

Setup uses two 4 by 4 products and caches the excited block of $\bar H$
and the three entries $g_0,g_A,g_B$ that both actions need. Each action
applies its corrections without assembling $J$. Work and output storage
grow linearly with the number of probe columns for this fixed dimer.

## Independent check

The standalone standard-library reference in [pin.py](pin.py) applies the
four scalar Hamiltonian rows to $(1,a,b,d+ab)$ to obtain $y$. It evaluates

$$
R=(y_A-a y_0,\ y_B-b y_0,\ y_D-b y_A-a y_B+(ab-d)y_0).
$$

Each coordinate enters at most quadratically with the others fixed.
Consequently $[R(t+e_j)-R(t-e_j)]/2$ gives column $j$ exactly with
rational arithmetic. The script prints the matrix, both mixed actions and
their bilinear value $107/128$ Ha for the example above. The tests replay
these fractions and check finite values and shapes with absolute tolerance
$10^{-12}$ Ha and zero relative tolerance. For $\lambda=e_A$ and $v=e_D$,
substituting the right action for the adjoint changes the scalar from
$-1/2$ to $-7/8$ Ha. The same identity check must reject this substitution.

For context, PySCF 2.15.1 reuses fixed-amplitude intermediates in
`pyscf/cc/ccsd_lambda.py` (`kernel`) and `pyscf/cc/gccsd_lambda.py`
(`make_intermediates`, `update_lambda`). Its update includes source terms
and divides by energy denominators. Those operations change the observable,
so the exact residual derivative supplies the reference here.
