# Tracking CAS(2,2) singlets across an avoided crossing

This CPU research example tracks three real singlets in two fixed orthonormal
orbitals. It assumes a common orbital order and phase throughout the scan.
Changing orbitals would require determinant overlaps in the new basis.
The model has no molecular integrals or orbital optimization.

## Run offline

From the assigned worktree root, use the prepared environment and the
interpreter selected by the research runner.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-cas-overlap-tracking
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
from tracking import solve, track

roots = track(*solve([-2, 2], 0.05))
print(roots.indices[-1].tolist())  # [1, 0, 2]
pair = track(*solve([-2, -1, -0.25, 0, 0.25, 1, 2], 1e-7))
print(pair.projectors.shape)  # (7, 3, 3)
PY
```

The independent pin emits one JSON object. Tests run it in a separate process.
The checked environment uses NumPy 2.6.0, SciPy 1.18.1 and PySCF 2.15.1.

## Model and reference

Use the basis of double occupation of orbital 0, double occupation of orbital 1
and the open-shell singlet. For dimensionless coordinate \(x\), define
\(\phi=\arctan(x/8)\), \(u=(\cos\phi,0,\sin\phi)^T\), \(v=(0,1,0)^T\)
and \(n=(-\sin\phi,0,\cos\phi)^T\). In Hartree the Hamiltonian is

\[
H=g[x(uu^T-vv^T)+uv^T+vu^T]+nn^T.
\]

`solve(grid, g)` diagonalizes the stacked Hamiltonians in the orthonormal
basis \(B=[u,v,n]\) with NumPy's `linalg.eigh`. In this basis

\[
B^T H B =
\begin{pmatrix}
gx & g & 0 \\
g & -gx & 0 \\
0 & 0 & 1
\end{pmatrix}.
\]

Multiplying the eigenvectors by \(B\) after the solve returns CI columns in
the common basis. This keeps roundoff from the 1-Hartree spectator out of
the small coupled block. At \(g=10^{-6}\) Hartree the minimum gap is
\(2\times10^{-6}\) Hartree, so the seven-point scan still tracks individual
roots. Their signed vectors and overlaps agree with the \(g=0.05\) pin
because positive rescaling of this block preserves its eigenvectors and
neither level crosses the spectator on this grid.

The pin uses the closed form. The two-dimensional block squares to
\(g^2(1+x^2)I\), giving energies \(\pm g\sqrt{1+x^2}\) and minimum gap
\(2g\) for positive \(g\). With \(\theta=\operatorname{atan2}(1,x)/2\),
the corresponding states are \(\sin\theta\,u-\cos\theta\,v\) and
\(\cos\theta\,u+\sin\theta\,v\). The state \(n\) has energy 1.

The symmetric CI array for \((a,b,d)\) has diagonal \((a,b)\) and both
off-diagonals equal to \(d/\sqrt{2}\). Its Frobenius inner product equals
the singlet-vector dot product. The pin uses PySCF
`pyscf/fci/addons.py` (`overlap`, lines 502–511) with two orbitals, one
electron of each spin and `s=None`. It scores all six permutations and records
the margin over the runner-up. PySCF's `StateSpecificFCISolver.kernel` in
`pyscf/mcscf/addons.py` selects a single energy index. The assignment across
frames is specific to this example.

## Tracking and checks

`track(energies, vectors, gap=1e-6)` accepts energies in Hartree of shape
`(frames, 3)` and orthonormal real CI columns of shape `(frames, 3, 3)`.
Before sorting, it raises `ValueError` if any entry of \(C^T C-I\) in any
frame exceeds \(10^{-12}\) in absolute value (zero relative tolerance).
Permutations must move energies with their columns. Each frame is sorted
before matching. Initial labels follow ascending energy. The tracker and pin
make the first component of maximum magnitude positive, counting the float64
value immediately below the maximum as tied. This only selects a sign.
For example, at the start of `[0, -1, 0, 1]` with \(g=0.05\) Hartree,
the lowest state is \((1,-1,0)^T/\sqrt{2}\) even if \(\sin(\pi/4)\) and
\(\cos(\pi/4)\) round to adjacent values.

For isolated roots, SciPy's
`optimize.linear_sum_assignment` maximizes the sum of matched entries of
\(|C_i^T C_{i+1}|^2\) (elementwise square). Sign flips leave this score
unchanged, so adjacent matrices can be computed together. Compose the
permutations along the scan and accumulate the signs of the matched entries
to keep adjacent overlaps positive. The tracker raises `ValueError` when a
matched overlap has magnitude at most \(3D\epsilon\), about \(2.0\times10^{-15}\)
for three components in float64. This allows \(D\epsilon\) for each of the
two computed unit vectors and their dot product for well-separated roots.
For example, on \([-4,16]\) the low pair's spectator directions \((1,0,2)\)
and \((-2,0,1)\) are orthogonal, so roundoff cannot determine a sign.
A tied assignment has no unique physical label.

`Roots` gives zero-based energy ranks, energies and signed columns in label
order, plus one fewer row of adjacent overlaps. At \(g=0.05\) Hartree the
seven-point grid above follows energy order. Jumping directly from −2 to 2
exchanges the first two labels and beats energy sorting.
The pin sorts analytic energies together with their vectors at every frame.
From 19 to 21 the positive branch passes the state at 1 Hartree, so
the final ranks are `[0, 2, 1]` while the labels stay on their branches.

For a persistent pair separated internally by less than `gap`, `Pair` gives
its spectrum, projectors, adjacent traces and the tracked spectator.
The pin requires exactly one adjacent energy gap below \(10^{-6}\) Hartree
at the same sorted ranks throughout the scan. The pair's normal \(w\) is the
remaining state. For the low pair \(w=n\) up to sign. At \(g=0.05\) Hartree
on \([19.97498,19.97499]\), the positive branch crosses 1 Hartree within
the upper pair, so the negative branch supplies \(w\).
The pin orients the first normal by the same initial sign rule and
each later normal by its overlap with the previous signed normal. From
−10 to 10 at \(g=10^{-8}\) Hartree this gives overlap \(9/41\).
Flipping the normal leaves projectors and traces unchanged.
The pair has no individual labels. The tracker rejects changing clusters and
three-way clusters. At \(g=10^{-7}\) Hartree the low pair stays below the
threshold throughout the fine scan. For any orthonormal basis \(Q_i\) of the
pair the independent normal-vector identities are

\[
P_i=Q_iQ_i^T=I-w_i w_i^T,\qquad
\|Q_i^T Q_{i+1}\|_F^2=\operatorname{tr}(P_iP_{i+1})
=1+(w_i^T w_{i+1})^2.
\]

Internal rotations preserve these quantities even though the rotated columns
need not individually diagonalize the split pair. Tests require exact ranks
and absolute errors at most \(10^{-12}\) with zero relative tolerance
(Hartree for energies, Frobenius norm for projector errors). They check
signs, permutations, rotations, orthogonality and idempotence, and expose
energy-only matching, an uncorrected sign flip and spectator contamination.

For basis size \(D\) and \(r\) roots, each dense solve costs \(O(D^3)\).
Overlaps cost \(O(Dr^2)\) per step and assignment costs \(O(r^3)\).
Scoring a block of width \(k\) uses \(O(Dk^2)\) work. Returning explicit
projectors adds \(O(D^2k)\) work and \(O(D^2)\) storage per frame.
