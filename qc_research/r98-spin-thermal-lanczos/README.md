# Thermal Lanczos on an open Heisenberg chain

This CPU research example uses four spin-½ sites, zero field and
$J=k_B=1$. It traces all $D=16$ states of
$H=\sum_{i=0}^2 \mathbf S_i\cdot\mathbf S_{i+1}$, with
$\mathbf S=\boldsymbol\sigma/2$ and site 0 the leftmost bit.
It reports total energy and heat capacity for the chain.

From the research checkout root with the offline Python environment available, run

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-spin-thermal-lanczos
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
import numpy as np
from thermal_lanczos import estimate, sign_probes

beta = [0, 0.0001, 0.25, 1, 2]
for probes in (np.eye(16), sign_probes()):
    result = estimate(probes, beta)
    print(np.column_stack((beta, result.moments[:, 0], result.energy, result.heat_capacity)))
PY
```

The first table uses a complete basis. Its row at β = 1 gives
Z ≈ 21.84919955, U ≈ −0.63302144 and C ≈ 0.61894362.
The second table uses 512 independent sign rows scaled by 1/4, drawn in
one call with NumPy PCG64 seed 98. Sampling changes the result.

## Estimator

`estimate(probes, beta, steps=16)` takes R real unit rows of length 16,
a vector of B finite nonnegative inverse temperatures, and a Lanczos cap
from 1 to 16. Its `per_probe` array has shape (R, B, 3) for powers k = 0, 1, 2.
The trace estimate `moments` has shape (B, 3). For each β it gives

$$
M_k=\frac{D}{R}\sum_r q_r^T H^k e^{-\beta H}q_r,\quad
Z=M_0,\quad U=M_1/Z,\quad C=\beta^2(M_2/Z-U^2).
$$

The factor D follows from the sign covariance $I/D$. A complete
orthonormal basis sums to the trace exactly at closure. Arbitrary unit
rows need not sample the trace faithfully. Ratios use the accumulated
moments. Each probe has unit zeroth moment at β = 0.

Parallel spins contribute +1/4 on a bond. Opposite spins contribute −1/4
and an exchange of amplitude 1/2. The code caches the diagonal and
bit-flip indices. Each Lanczos step removes the preceding and current
basis directions, then reorthogonalizes against the accumulated basis.
It stops at the cap or residual norm ≤ 64 times float64 epsilon times
the bond norm bound $3(3/4)$. For the tridiagonal projection
$T=W\operatorname{diag}(\theta)W^T$, each probe starts at the
first basis vector. Its quadrature is therefore
$\sum_a W_{0a}^2\theta_a^k e^{-\beta\theta_a}$, exact when the
Krylov space is invariant. SciPy 1.18.1 `scipy/linalg/_decomp.py`
`eigh_tridiagonal` solves once per probe for all temperatures.

For m steps and L sites, each probe uses at most O(mLD + m²D + m³ + Bm)
work for exchanges, reorthogonalization, tridiagonal diagonalization
and thermal sums. Storage is O(LD + mD + m² + Bm) plus inputs and
O(RB) outputs. This fixed four-site example uses unshifted exponentials
and is validated only on the displayed grid. Extreme β can overflow or
lose precision in the variance. Truncation can bias the moments.

## Independent checks

The executable pin emits one JSON record. NumPy 2.6.0 `kron`
(`numpy/lib/_shape_base_impl.py`) embeds Pauli bonds. After checking
Hermiticity and zero imaginary part, `eigh` (`numpy/linalg/_linalg.py`)
diagonalizes the real matrix, retaining all multiplicities. Dense and
analytic trace moments must agree to absolute error 1e−12.

The polarized quintet has energy 3/4. In the one-flip sector the matrix
is $3I/4-L_{\rm path}/2$ for the graph Laplacian of the open path.
Removing the uniform state leaves triplets at −1/4 and −1/4 ± 1/√2.
The nine distinct Pauli strings are traceless and mutually orthogonal,
so Tr H = 0 and Tr H² = 16 × 9/16 = 9. The two remaining singlets have
sum −3/2 and sum of squares 21/8, giving −3/4 ± √3/2.

With dense eigenvectors V and energies E, the test projects every supplied
probe onto V and weights each spectral term by $|(V^Tq)_a|^2$.
Probe moments, the complete trace and same-probe U and C must agree
within 1e−11, with zero relative tolerance. The complete sweep gives
U(0) = C(0) = 0 and M₂(0)/D = 9/16. At β = 0.0001 both −U/β and C/β²
must be within 4e−5 of 9/16.

For $A=V\operatorname{diag}(E^k e^{-\beta E})V^T$, the diagonal
contribution is fixed for sign probes. Each off-diagonal pair appears
twice, and distinct unordered sign products are uncorrelated. The test
bounds each seeded Mₖ/D error by
$4\sqrt{2\sum_{i\ne j} A_{ij}^2/(R D^2)}+10^{-11}$.
This deterministic seed check uses the exact sampling variance.
Dropping D must fail Z(0) = 16 by returning 1. One Lanczos step on
the Néel state 0101 must miss the second moment at β = 0 by
$3(1/2)^2=3/4$ from the three allowed exchanges.
