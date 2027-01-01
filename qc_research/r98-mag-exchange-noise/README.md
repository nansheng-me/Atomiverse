# Four-state exchange uncertainty for one ordered bond

`exchange_covariance` takes the full 36 × 36 covariance of the measured energies
in meV². It returns a float64 12 × 12 covariance in meV² on CPU. The first nine
rows and columns describe the exchange tensor in order
`xx xy xz yx yy yz zx zy zz`. The last three describe the Dzyaloshinskii–Moriya
vector (DMI) in order `x y z`. The upper right block gives their cross covariance.

Run from the checkout root with the local research environment active.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/r98-mag-exchange-noise "$py" -B - <<'PY'
import numpy as np
from exchange_noise import exchange_covariance

# Independent energies with a standard deviation of 0.2 meV.
joint = exchange_covariance(0.2**2 * np.eye(36))
print(joint[0, 0], joint[9, 9])  # Var(J_xx) ≈ 0.010, Var(D_x) ≈ 0.005 meV²
PY
"$py" -B qc_research/r98-mag-exchange-noise/pin.py
bash qc_research/check.sh r98-mag-exchange-noise
```

## Convention and propagation

Use unit spins on the ordered bond $i,j$ with
$H=S_i^T J S_j$ and antisymmetric contribution
$+D\cdot(S_i\times S_j)$. For each Cartesian pair $a,b$, order the energies
as `++ +- -+ --` for spins $s e_a,t e_b$. Use this same pair and sign order on
both axes of the input. In meV the model is

$$
E_{ab}(s,t)=c_{ab}+s h_{ab}+t k_{ab}+st J_{ab}+\epsilon_{abst}.
$$

Weighting by $st/4$ cancels the offset and both one-spin terms.
With $W=I_9\otimes(1,-1,-1,1)/4$, the fitted tensor in row-major order is $WE$.
Let $A$ take the half differences
$(J_{yz}-J_{zy},J_{zx}-J_{xz},J_{xy}-J_{yx})/2$.
Stacking $W$ above $AW$ gives $B$, so the joint covariance is
$C=B\Sigma_E B^T$. Contracting the two sign axes of the quartet blocks
and then differencing rows and columns preserves correlations across pairs.
Halving each operand before subtraction keeps the result finite even when
the unscaled difference exceeds the float64 range.
For $p=9$ pairs, work and storage scale as $O(p^2)$ with fixed quartet size.

Supply a finite real symmetric positive semidefinite covariance. Singular
noise, including a common shift, is valid. The function checks shape, real
type and finiteness, and assumes symmetry and positive semidefiniteness.
Object arrays may contain real numbers. Complex values, structured records,
dates, time intervals and text raise `ValueError` before conversion to float64,
including when stored in object arrays.
Propagation requires finite second moments. It does not estimate the input
noise, compute electronic energies or account for bias in the spin model.

## Independent check

[pin.py](pin.py) emits one JSON record. Its 36 × 38 factor $F$ in meV joins
$0.2 I_{36}$, a common column of 0.3 and
$0.4 v\otimes(1,-0.5,0.25,0)$ with $v=(1,2,-1,-2,1,3,1,-3,2)$.
The energy covariance is $FF^T$. The pin fits all four coefficients using
design rows $(1,s,t,st)$ and computes $D=\frac12\sum_{ab} J_{ab}(e_a\times e_b)$.
Fitting each column of $F$ gives responses $R$ and exact covariance $RR^T$.
The second check fits 16,384 independent Gaussian draws $E_0+ZF^T$
from PCG64 seed 98 with a nonsymmetric tensor and nonzero nuisance terms.
It uses NumPy 2.6.0 functions `numpy.linalg.solve` (`linalg/_linalg.py`),
`numpy.cross` (`_core/numeric.py`) and `numpy.cov` (`lib/_function_base_impl.py`,
sample rows, divisor $N-1$). The pin is independent of the propagation code.

All entries must match the exact fit with absolute tolerance $10^{-12}$ meV²
and relative tolerance $10^{-12}$. Symmetry, eigenvalue nonnegativity and
common-shift cancellation allow $10^{-12}$ meV² roundoff. For Gaussian repeats
the entrywise bound for the sample covariance $S$ uses the exact reference $C$
in the standard error,

$$
|S_{ij}-C_{\mathrm{CPU},ij}| \le
6\sqrt{(C_{ii} C_{jj}+C_{ij}^2)/(N-1)} + 10^{-12}\ \mathrm{meV}^2.
$$

Discarding energy correlations fails this bound for both
`Cov(J_yz,J_zy)` and `Cov(D_x,D_y)`. Reversing the DMI sign changes the
cross block even though the DMI covariance alone stays unchanged.
