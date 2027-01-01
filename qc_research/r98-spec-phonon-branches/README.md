# Following phonon branches through a crossing

This CPU example follows two modes that exchange frequency order while a
third mode rotates smoothly. The model has three dimensionless coordinates.
It tests label continuity and the mass metric. It makes no material prediction
and has no statistical uncertainty.

## Run from the worktree root

In the offline environment, use the Python interpreter selected by the research
runner. The pin writes one JSON record for both grids.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-spec-phonon-branches
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
import numpy as np
from branches import track
from test_branches import MASSES, solve

grid = np.linspace(-1, 1, 5)
values, displacements = solve(grid)
lam, u = track(MASSES, values, displacements)
print(np.sqrt(lam))  # rows follow the path, columns retain the initial labels
PY
```

Supply positive masses per coordinate, real squared frequencies of shape
`(points, modes)` and real or complex Cartesian columns of shape
`(points, coordinates, modes)`. Each frame must satisfy \(U^\dagger M U=I\).
The first frame fixes label order and phases. The two returned arrays retain
the input shapes and Cartesian convention. The tracker accepts eigenpairs
from any solver. The example uses NumPy 2.6.0 `numpy/linalg/_linalg.py`
`eigh` on a batch of mass-scaled matrices and divides the columns by
the square roots of the masses.

## Independent solution

Let \(t=-\cos q\), \(-1\le t\le 1\), \(M=\mathrm{diag}(1,4,9)\) and
\(S=\sqrt M\). The explicit matrices in `test_branches.py` define
\(K=(K_0+tK_1)/9\) and \(Ku=\lambda Mu\), with \(\lambda=\omega^2\).
In the orthonormal basis \(a=(1,2,2)/3\), \(b=(2,1,-2)/3\),
\(c=(-2,2,-1)/3\), the matrix \(S^{-1}KS^{-1}\) becomes

\[
\begin{pmatrix}4+t&0&t\\0&4-t&0\\t&0&9\end{pmatrix}.
\]

Direct diagonalization of the two-dimensional plane gives
\(d=\mathrm{hypot}(5-t,2t)\), \(\theta=\tfrac12\mathrm{atan2}(2t,5-t)\).
In incoming order the eigenvalues and weighted columns are

\[
\lambda=\big((13+t-d)/2,\ 4-t,\ (13+t+d)/2\big),\qquad
SU=[a\cos\theta-c\sin\theta,\ b,\ a\sin\theta+c\cos\theta].
\]

`pin.py` evaluates these formulas, the positive square roots and one
projector per resolved mode. At zero the frequencies are \((2,2,3)\).
The two projectors are \(I-cc^T\) and \(cc^T\). Only the doublet subspace
is fixed by the eigenproblem. Its incoming overlap with \([a,b]\) is
\(\mathrm{diag}(\cos\theta_{\rm prev},1)\), positive on both grids.
Thus the closest frame is \([a,b]\) up to the incoming phases.

SciPy 1.18.1 `scipy/linalg/_decomp.py` `eigh(K, M, driver="gvd")`
independently solves the Cartesian generalized problem. The test compares
unordered spectra and projectors after scaling columns by \(S\), summing
over the doublet at zero. The closed form fixes the continuation.
PySCF's `pyscf/eph/rhf.py` `solve_hmat` treats a single spectrum and
provides no reference for the labels along this path.

## Assignment and transport

At each step, group sorted eigenvalues from the smallest remaining value
while the full spread is at most \(10^{-12}\) in squared-frequency units.
For \(O=(SU_{\rm prev})^\dagger SU_{\rm cur}\), the score of label \(i\)
for block \(B\) is \(\sum_{j\in B}|O_{ij}|^2\). This is the squared length
of its projection, invariant under a unitary basis change in the block.
Repeat each score column \(|B|\) times and maximize the total with
`scipy.optimize.linear_sum_assignment` (SciPy `_lsap`). This assigns
exactly the required number of labels to each block.

For assigned labels in incoming order, let \(X\) be the current weighted
block and \(Y\) the corresponding previous columns. If
\(X^\dagger Y=L\Sigma R^\dagger\), then \(W=LR^\dagger\) minimizes
\(\|XW-Y\|_F\). The adjoint of the assigned overlap
already gives \(X^\dagger Y\). One `numpy.linalg.svd` supplies both the
smallest singular value for the rank check and the factors for the rotation.
Carry \(XW\) into the next step. Isolated columns receive only a phase to
give positive overlap.
Within unresolved blocks the sorted values accompany incoming labels,
with individual values meaningful only to the block tolerance.

For \(n\) coordinates and \(m\) modes the dense overlap, assignment and
alignment cost \(O(nm^2+m^3)\) per step. The tracker forms no coordinate
projectors. It rejects an unresolved anchor and assigned overlaps with
singular values at or below \(10^{-12}\). Widely spaced points or ties
between distinct block assignments can still make continuation ambiguous.

## Checks and limits

The tests use absolute tolerances only. Eigenvalues, frequencies,
mass orthonormality and aligned weighted columns must agree to
\(10^{-12}\), and projector Frobenius errors must be at most \(10^{-12}\).
The maximum absolute entry of \(KU-MU\,\mathrm{diag}(\lambda)\) must be
at most \(10^{-11}\). Each label's phase is fixed once at the anchor.
The tests rotate the doublet, permute and rephase columns after the anchor,
and check both outgoing modes and the spectator.

On the five- and nine-point grids, the largest dense-versus-analytic errors
were \(3.56\times10^{-15}\) or less in squared frequency and
\(5.47\times10^{-15}\) or less in projector Frobenius norm.
Separately, refining the grid left the tracked frequencies unchanged at
shared points and changed weighted columns by at most \(1.89\times10^{-15}\).
These are numerical checks on this model.

Sorting by frequency swaps the outgoing labels and misses a frequency by
about 0.45059 at \(t=1\). For the step from \(-0.5\) to zero, rotating
the doublet by rows \((0.6,-0.8),(0.8,0.6)\) and aligning in the unweighted
Cartesian metric preserves its projector but misses a weighted column
entry by about 0.02934. The tests require both controls to fail the same
transport comparison used for the candidate.
