# Quadratic magnetic anisotropy from directional energies

This CPU research example fits a **synthetic**, noise-free model in meV.
For a unit magnetization direction $n$, the energy is $E(n)=c+n^T K n$.
Only the symmetric part of $K$ contributes. Adding a multiple of the identity
shifts every energy equally, so we absorb that shift into $c$ and impose
$K_{zz}=-K_{xx}-K_{yy}$.

## Run from the checkout root

Use the offline research environment. The first command selects the same
Python interpreter as the scoped test runner. The pin prints one JSON record
with exact fractions as strings. The example fits its nine directions and
reports the absolute error on a tenth direction.

```bash
source <(grep '^py=' qc_research/check.sh)
d=qc_research/r98-mag-anisotropy-fit
"$py" -B "$d/pin.py"
PYTHONPATH="$d" "$py" -B - <<'PY'
import json
import subprocess
import sys
from fractions import Fraction

import numpy as np
from anisotropy import fit

pin = "qc_research/r98-mag-anisotropy-fit/pin.py"
ref = json.loads(subprocess.check_output([sys.executable, "-B", pin]))
n = np.array(ref["directions"], dtype=float)
n /= np.linalg.vector_norm(n, axis=1, keepdims=True)
e = np.array([float(Fraction(v)) for v in ref["energies_mev"]])
result = fit(n, e)
u = np.array(ref["held_out_direction"]) / np.sqrt(3)
prediction = result.offset + u @ result.tensor @ u
print("rank", result.rank, "minimum (meV)", result.minimum_energy)
print("held-out error (meV)", abs(prediction - float(Fraction(ref["held_out_mev"]))))
print("minimum-space projector", result.minimum_space @ result.minimum_space.T)
PY
bash qc_research/check.sh r98-mag-anisotropy-fit
```

## Fit and interpretation

[fit](anisotropy.py) takes finite float64 arrays of shapes `(N, 3)` and
`(N,)`. Each norm must differ from one by at most $10^{-12}$. The design row
for $(x,y,z)$ is $(1,x^2-z^2,y^2-z^2,2xy,2xz,2yz)$, multiplying
$(c,K_{xx},K_{yy},K_{xy},K_{xz},K_{yz})$. NumPy 2.6.0
(`numpy/linalg/_linalg.py`, `lstsq`) solves the unweighted least-squares
problem and returns the rank and singular values in the same call.
We fit $E_i-E_0$ and add the first energy $E_0$ back to the fitted offset.
The constant design column absorbs this shift. This keeps a large common
energy from splitting a degenerate minimum through roundoff in the solve.
Differences already lost when storing the input energies cannot be recovered.
The six columns take linear time and storage in $N$ at fixed tensor size.

- **Directional coverage.** Fewer than six observations or rank below six
  at a relative singular-value cutoff of $10^{-12}$ raises `ValueError`.
  The ratio of the largest to smallest returned singular values measures
  conditioning. Twelve equally spaced equatorial directions span only
  $1,\cos(2\phi),\sin(2\phi)$. Changing $K_{xz}$ by 1 meV leaves their
  energies unchanged and shifts the positive $xz$ bisector by 1 meV.
  Rotating the whole experiment preserves that ambiguity.
- **Easy directions.** NumPy's `eigh` returns the ascending tensor spectrum.
  The minimum energy is the offset plus its first entry. The columns of
  `minimum_space` span all eigenvectors within $10^{-12}$ meV of the lowest.
  Compare projectors to ignore signs and basis rotations. For
  $K=\mathrm{diag}(-1,-1,2)$ meV the entire equator minimizes the energy.
- **Model error.** A full-rank fit still needs a prediction check. The term
  $27x^2y^2z^2$ meV vanishes on every training direction here, yet adds
  1 meV at the held-out direction. One prediction cannot bound errors at
  other angles or establish accuracy for noisy data or real materials.

## Independent reference

[The pin](pin.py) uses Python's `fractions.Fraction` and `math.sumprod`.
For integer $d\ne0$ it evaluates
$7+\sum_i\lambda_i(q_i\cdot d)^2/(d\cdot d)$ in meV, with
$\lambda=(-4,1,3)$ meV and orthonormal axes
$q_1=(1,2,2)/3$, $q_2=(2,1,-2)/3$, $q_3=(-2,2,-1)/3$.
The squared direction cosines sum to one. Their weighted mean reaches
$-4$ meV only at $\pm q_1$, giving a minimum of **3 meV**.

The Cartesian mean gives $c=7$ meV and $K_{ii}=E(e_i)-c$.
For $b_\pm=(e_i\pm e_j)/\sqrt{2}$ the diagonal terms cancel in
$K_{ij}=[E(b_+)-E(b_-)]/2$. This gives
$K=\frac{1}{3}\begin{pmatrix}4&-6&-2\\-6&-1&-8\\-2&-8&-3\end{pmatrix}$
meV. The pin verifies $Kq_i=\lambda_i q_i$ exactly. The fit must recover
rank six and predict $31/9$ meV at $(1,1,1)/\sqrt{3}$.
[Tests](test_anisotropy.py) use zero relative tolerance and absolute
tolerance $10^{-12}$ meV for energies and tensor entries, and $10^{-12}$
dimensionless for projector entries.
