# Finite-momentum screened BSE attraction

`direct.direct_kernel(occupied, empty, screened, total_momentum)` returns the
signed resonant direct contribution in Hartree on CPU. Both axes of the dense
complex128 matrix enumerate `(k, i, a)` with empty band `a` fastest. The hole
is in occupied band `i` at `k`. Its electron is at `k + Q`, where `Q` is
`total_momentum` in integer mesh steps. Indices wrap on a uniform cyclic mesh.

Run from the repository root in Bash. The example screens the bare model
independently at each transfer, then checks the output against a real-space
projection. The standalone pin prints one JSON line with both matrix parts.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/bse-k-direct/pin.py
PYTHONPATH=qc_research/bse-k-direct "$py" -B - <<'PY'
import numpy as np
from direct import direct_kernel
from pin import ALPHA, model, reference

u, bare = model()
vq = np.fft.fft(bare, axis=0)
wq = np.linalg.solve(np.eye(4) + ALPHA * vq, vq)
kernel = direct_kernel(u[:, :, :2], u[:, :, 2:], wq, total_momentum=1)
pin = reference()
expected = np.array(pin["real"]) + 1j * np.array(pin["imag"])
np.testing.assert_allclose(kernel, expected, atol=1e-12, rtol=0, equal_nan=False)
print(kernel.shape, np.max(np.abs(kernel - expected)), "Ha")
PY
bash qc_research/check.sh bse-k-direct
```

## Momentum convention and cost

Use finite cell coefficients of shape `(N, d, bands)` on the same orthonormal
site basis, with $N$ mesh points and $d$ sites. Supply static `screened` of
shape `(N, d, d)` in Ha. Each block must be Hermitian and $W_{-q}=W_q^*$
(entrywise conjugation), both within $10^{-12}$ Ha absolute. The Fourier
convention for electron cell $R$ and hole cell $S$ is

$$
W_q = \sum_{D=0}^{N-1} e^{-2\pi i q D/N} W_D, \qquad D=R-S,\qquad q=k-k'.
$$

The electron and hole Bloch phases in a matrix element combine to
$e^{-2\pi i q(R-S)/N}$. The two electron shifts $Q$ cancel in this phase.
Summing over the common cell gives $N$ against the four normalization factors
$N^{-1/2}$. The shift remains in the electron coefficients. For empty
coefficients $C$ and occupied coefficients $O$ the result is

$$
K_{kia,k'jb}=-\frac{1}{N}\sum_{s,t}
\underbrace{C^*_{k+Q,s,a}C_{k'+Q,s,b}}_{E_{ab,s}}
W_q[s,t]\,
\underbrace{O_{k,t,i}O^*_{k',t,j}}_{H_{ij,t}} .
$$

Reversing the transitions conjugates both pair densities and reverses $q$,
so the raw matrix is Hermitian. For each $q$ the implementation batches all
$k$ with $k'=k-q$, computes $E(W_q H^T)$ with an ordinary transpose, and
reorders band axes from `a,b,i,j` to `i,a,j,b`. It evaluates both directions
independently. With $o$ occupied and $v$ empty bands the contractions cost
$O(N^2(d^2 o^2 + d o^2 v^2))$. The output holds $(Nov)^2$ complex entries.
Temporary pair and block storage scales as $O(N[d(o^2+v^2)+o^2v^2])$,
plus $O(Nd^2)$ for input checks.

## Independent check and limits

The pin uses three cells of four sites and two bands per sector.
For zero-based indices $U_{ksn}=e^{2\pi i k^2s/11}e^{2\pi i sn/4}/2$.
In Ha, $V_0=\mathrm{diag}(1,2,3,4)/4+0.03\,\mathbf{1}\mathbf{1}^T$,
$V_1$ maps site $t$ to $(t+1)\bmod 4$ with weight 0.05, and $V_2=V_1^T$.
The full 12-site matrix uses blocks $V_{R-S}$. A local model polarizability
$P=-\alpha I$ with $\alpha=0.5$ inverse Ha gives $(I+\alpha V)W=V$.

For $Q=1$ the electron momenta are explicitly $[1,2,0]$. The pin forms
$\psi_{kn}(R,s)=e^{2\pi i kR/N}U_{ksn}/\sqrt N$ and columns
$\Phi_{kia}(x,y)=\psi_{k+Q,a}(x)\psi_{k,i}(y)^*$.
Scaling each electron–hole row by $-W(x,y)$ before projecting with
$\Phi^\dagger$ avoids any momentum-transfer lookup. The regression checks
all 144 entries, Hermiticity and the Dyson residual to $10^{-12}$ Ha
absolute, plus orbital and pair orthonormality to $10^{-12}$. Relative
tolerance is zero. Substituting $Q=0$ must preserve Hermiticity but miss the
pin by more than $10^{-8}$ Ha. Adding $10^{-5}i$ Ha to one off-diagonal
entry must fail the Hermiticity check.

This CPU research model assumes a static site interaction. It omits the gap,
exchange, coupling to antiresonant transitions and any material-specific
screening calculation. It makes no prediction of excitation energies.

## Reference conventions

- [Real Γ fixture](../fixtures/bse/bse.py), `solve`, subtracts the screened
  direct term. [Its tests](../fixtures/bse/test_bse.py), `test_scalar` and
  `test_full_dyson_and_spin`, check its sign and screening.
  [The iterative fixture](../fixtures/bse/iterative.py), `operator` and
  `screen`, uses the same band order and a dense Dyson check.
- PySCF 2.15.1 `gw/bse.py` functions `bse_full_diagonalization` and
  `_get_lpq_bar` give the molecular screened contraction. In
  `pbc/tdscf/krhf.py`, `get_ab` and its `add_hf_` use shifted bare integrals
  with weight $1/N$. The shift in `pbc/lib/kpts_helper.py:get_kconserv_ria`
  corresponds to $-Q$ here. `pbc/gw/krgw_ac.py:get_rho_response` and
  `get_sigma` illustrate transfer-resolved screening. The numerical reference
  for this finite-$Q$ model comes entirely from the dense projection above.
