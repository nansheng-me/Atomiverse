# A zero residual in the wrong CAS sector

This CPU example asks for the **lowest even spatial-parity root** of a real
CAS(2,2) Hamiltonian. The one-alpha, one-beta determinants are ordered
`00, 01, 10, 11`, with beta varying fastest. Orbital parities `(+1, -1)`
give determinant parity $S = \mathrm{diag}(1,-1,-1,1)$.

Run from the worktree root in the prepared offline environment.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/cas-sector/pin.py
bash qc_research/check.sh cas-sector
```

To run just the iteration, use the same shell. The example supplies the
integrals directly and needs only NumPy and SciPy.

```bash
PYTHONPATH=qc_research/cas-sector "$py" -B - <<'PY'
import numpy as np
from sector import OppositeSpin, solve

h = np.diag([0.0, 0.25])
eri = np.zeros((2, 2, 2, 2))
eri[0, 0, 0, 0], eri[1, 1, 1, 1] = 1.0, 1.25
eri[0, 0, 1, 1] = eri[1, 1, 0, 0] = 0.25
eri[0, 1, 0, 1] = eri[0, 1, 1, 0] = eri[1, 0, 0, 1] = eri[1, 0, 1, 0] = 0.125
model = OppositeSpin(h, eri)
even = np.kron([1, -1], [1, -1]) == 1
seed = np.array([0, 1, 1, 0]) / np.sqrt(2)
pair = solve(model.apply, model.diagonal(), even, seed, budget=2)
print(pair)
assert pair.reseeded and pair.actions == 2 and pair.stop == "residual"
PY
```

## What the pin checks

All energies and integrals are in Hartree with zero core offset. For the
inputs above, the even block has diagonal entries
$A=2h_{00}+(00|00)$ and $B=2h_{11}+(11|11)$. Both parity blocks have
coupling $K=(01|01)$. The lower even energy is

$$
E_+ = (A+B-\sqrt{(A-B)^2+4K^2})/2 = 0.9797152924789525.
$$

The odd block has equal diagonal entries $C=h_{00}+h_{11}+(00|11)$.
The starting vector $w=(0,1,1,0)^T/\sqrt{2}$ is an exact odd eigenvector
at $C+K=0.625$. With the identity mask, the same iteration stops after
one action. Its forbidden norm is one. The regression requires rejection
specifically for that symmetry violation and separately requires an energy
gap larger than 0.01 Ha. A second control starts at the upper even root
and fails the rank check despite passing symmetry and residual checks.

The independent pin uses PySCF 2.15.1
`pyscf/fci/direct_spin1.py::pspace` and `make_hdiag`. The former calls
`FCIpspace_h0tril` in `pyscf/lib/mcscf/fci_contract.c` to fill the lower
triangle from determinant differences. The pin checks and sorts the four
addresses, checks Hermiticity and $[H,S]=0$, diagonalizes the entire matrix
with `numpy.linalg.eigh` and selects the first even eigenvector. It verifies
the analytic energy and the odd seed equation and emits one JSON record.
The tests compare $xx^T$ so the sign of the eigenvector is immaterial.

All tolerances are absolute. Energy errors, the full residual norm,
Hermiticity and commutator errors are at most $10^{-12}$ Ha. Normalization
error and forbidden norm $\|(I-P)x\|$ are at most $10^{-12}$ for accepted
roots. Projector error is at most $10^{-11}$. Vector norms are Euclidean
and matrix norms are Frobenius.

## How the budget works

For opposite spins, the one-body terms change one occupied orbital and the
Coulomb term couples both. The CPU action contracts chemist's integrals
directly with the reshaped CI vector using

$$
H_{ij,kl}=h_{ik}\delta_{jl}+\delta_{ik}h_{jl}+(ik|jl).
$$

Supply a callable taking one flat real vector to its full image and the
matching diagonal to `solve`. The solver saves each basis vector before
calling the action, so the action may overwrite its input and return it.
The boolean mask represents $P=(I+S)/2$.
An empty sector or a zero or nonfinite seed is invalid. If projection
annihilates a valid seed, the solver restarts once on the allowed
determinant with smallest diagonal energy and sets `reseeded`.

Each new column of $V$ costs one action, including the first. The solver
caches $W=HV$, updates one row and column of $V^TW$ and uses
`scipy.linalg.eigh` for its lowest Ritz pair $(\theta,y)$. It forms
$x=Vy$ and the **full** residual $r=Wy-\theta x$ from cached columns.
Only the correction $P[r/(\theta-\mathrm{diag}(H))]$ is restricted,
with a sign-preserving denominator floor of $10^{-8}$ Ha. Two passes
remove the previous basis before normalization. The diagonal, reseed
and external reference checks consume no solver actions.

A `residual` stop means $\|r\|\le 10^{-12}$ Ha. A `budget` or `dependent`
stop returns the last estimate without convergence. One action on this
projected seed leaves a residual of 0.125 Ha. Two span the even block.
An exact starting eigenvector can miss a lower eigenvalue in an unexplored
direction. The independent rank check is essential.

The iteration follows Davidson's diagonal correction method (1975).
For comparison, PySCF's `fci/direct_spin1_symm.py::sym_allowed_indices`
combines string irreps by XOR, and `lib/linalg_helper.py::davidson1`
caches images. Here a full-length mask preserves visibility of leakage
and an explicit action count bounds work. For $n$ orbitals and $m$ trial
vectors, each dense integral contraction costs $O(n^4)$, each incremental
projection and orthogonalization costs $O(n^2 m)$ and each small eigensolve
costs $O(m^3)$. Storage is $O(n^4+n^2 m+m^2)$ including integrals.

This isolated model assumes real symmetric, parity-conserving inputs. It
covers one electron of each spin, a single root and a diagonal parity
operator. It provides no orbital optimization, general spin adaptation,
large-system benchmark or device implementation.
