# Full BSE roots and the Tamm–Dancoff limit

`bse_full.roots(A, B)` returns all signed excitation energies in Hartree (Ha),
in ascending order with multiplicities. Supply matching nonempty real float64
symmetric matrices in Ha. Use the same transition order for both blocks.
The Γ fixture orders occupied–empty pairs `ia` with `a` varying fastest.

Run this CPU example from the repository root in Bash. The first calculation
couples resonant and antiresonant amplitudes. The second switches off coupling
to recover the Tamm–Dancoff approximation (TDA).

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/bse-full "$py" -B - <<'PY'
import numpy as np
from bse_full import roots

A = np.array([[0.6, 0.08], [0.08, 0.9]])
B = np.array([[0.07, 0.04], [0.04, -0.03]])
print(roots(A, B))                 # [-0.91768197 -0.57589912  0.57589912  0.91768197]
print(roots(A, np.zeros_like(B)))  # [-0.92 -0.58  0.58  0.92]
PY
```

## Reduction and limits

For $N$ transitions the full eigenproblem is

$$
\begin{pmatrix}A&B\\-B&-A\end{pmatrix}
\begin{pmatrix}X\\Y\end{pmatrix}=\omega\begin{pmatrix}X\\Y\end{pmatrix}.
$$

Write $P=A+B$, $M=A-B$, $u=X+Y$ and $v=X-Y$.
Then $Pu=\omega v$ and $Mv=\omega u$, so $MPu=\omega^2u$.
The CPU solver factors both blocks with SciPy's `cholesky`,
$M=R_M^T R_M$ and $P=R_P^T R_P$. For $C=R_M R_P^T$,

$$
(R_M^T)^{-1} MP R_M^T = R_M P R_M^T = CC^T.
$$

The singular values of $C$ are therefore the positive frequencies.
`svdvals(C)` avoids forming their squares, which can lose small stable modes
to roundoff. At $B=0$ the solver reuses one factor for both blocks. In this
case $C=R_A R_A^T$ has the same positive eigenvalues as
$A=R_A^T R_A$. Taking both signs gives the full spectrum in $O(N^3)$ work
and $O(N^2)$ storage.

Both blocks must be numerically positive definite. A zero mode can acquire
a positive Cholesky pivot through roundoff. For each block, LAPACK's
`dpocon` uses its factor and its own 1-norm to estimate the reciprocal
condition number. The solver rejects estimates at or below $N$ times
float64 machine epsilon. This can exclude extremely ill-conditioned
positive definite inputs. Invalid blocks (including nonfinite entries or
absolute asymmetry above 1e-13 Ha), failed stability checks and nonpositive
or nonfinite frequencies raise `ValueError`.
This dense CPU model returns energies only. It excludes complex orbitals,
unstable modes, optical strengths and convergence over a periodic k mesh.

## Independent checks

Run the scoped tests and reproduce the offline pins from the repository root.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
bash qc_research/check.sh bse-full
"$py" -B qc_research/bse-full/pin.py | diff -u qc_research/bse-full/pins.jsonl -
```

[pin.py](pin.py) uses SciPy 1.18.1 `scipy.linalg.eigvals` on the full
nonsymmetric matrix and `eigvalsh(A)` for the TDA cross-check. It checks
finiteness, imaginary parts, signs and opposite pairs. The [pins](pins.jsonl)
include library versions for exact regeneration. The tests compare every
signed root with zero relative tolerance, absolute tolerance 1e-13 Ha for
one transition and 1e-11 Ha for the noncommuting and repeated-root cases.
The negative control requires that removing coupling from the noncommuting
case changes a root by more than 1e-6 Ha and fails the full comparison while
passing TDA.

The regression uses [TestBSE.test_scalar](../fixtures/bse/test_bse.py)
and [solve](../fixtures/bse/bse.py) for the static singlet block, screened
interaction and TDA energy. For a gap of 0.5 Ha and rank-one pair factor
$F=\left(\begin{smallmatrix}0.2&0.1\\0.1&0.3\end{smallmatrix}\right)$,
the dielectric factor is $1+4(0.1)^2/0.5=1.08$. This gives
$A=0.5+0.02-0.06/1.08$ and $B=2V_{01,01}-W_{01,10}=0.02-0.01/1.08$
in Ha. The analytic roots are $\pm\sqrt{A^2-B^2}$.

For an optional offline check, PySCF 2.15.1 `pyscf/gw/bse.py`
(`_get_lpq_bar` and `bse_full_diagonalization`) screens in auxiliary space
and solves the full problem with `eigh(P, M, type=3)`. See also
[Eq. 15 of the response formulation](https://doi.org/10.1063/1.477483).
Run in the same shell to obtain the positive full and TDA roots in Ha.

```bash
"$py" -B - <<'PY'
import numpy as np
from pyscf.gw.bse import bse_full_diagonalization

f = np.array([[[[0.2, 0.1], [0.1, 0.3]]]])
e = np.array([[-0.3, 0.2]])
for tda in (False, True):
    print(bse_full_diagonalization("s", [1], e, f, TDA=tda)[0])
PY
```
