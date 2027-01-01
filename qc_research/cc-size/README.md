# Size consistency of pair doubles

For two noninteracting fragments, the ground-state energy should satisfy
\(E_{AB}=E_A+E_B\). This CPU example solves three separate coupled-cluster
(CC) problems. Each fragment has one electron pair and only two states,
a reference and a pair excitation. The reference has zero energy, so all
energies are also correlation energies. This model excludes singles,
interfragment interactions and charge transfer. It does not test a
molecular CC implementation or a GPU backend.

## Run offline

From the worktree root, use Bash and the interpreter selected by the research runner.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/cc-size/pin.py
PYTHONPATH=qc_research/cc-size "$py" -B - <<'PY'
from cc_size import calc_energy
from pin import A, B

ea, eb, eab = calc_energy(A), calc_energy(B), calc_energy(A, B)
print("A, B, AB and defect (Ha)", ea, eb, eab, eab - ea - eb)
PY
bash qc_research/check.sh cc-size
```

The pin script prints a JSON reference record. The CPU energies should
be approximately −0.25, −0.15 and −0.40 Ha. Each argument to
`calc_energy(a, b=None)` is a finite real pair \((\Delta,v)\) in Hartree
with \(\Delta>0\). Both the solver and the reference convert real entries
to floating point before arithmetic, including unsigned NumPy integers.
Omit the second argument for a monomer. The function
returns a scalar in Hartree and raises on invalid inputs or failed convergence.
The example takes both input pairs from [pin.py](pin.py).

## Equations

In the ordered local basis \((0,1)\), each fragment \(F\) has Hamiltonian

\[
h_F=\begin{pmatrix}0&v_F\\v_F&\Delta_F\end{pmatrix}.
\]

The excitation \(X_F=|1\rangle\langle0|\) squares to zero. Excitations on
different fragments commute. Expanding the exponential therefore gives

\[
e^{t_A X_A+t_B X_B}|00\rangle
=(1+t_A X_A)(1+t_B X_B)|00\rangle,
\qquad c=(1,t_B,t_A,t_A t_B)
\]

in basis order \(00,01,10,11\). The last component describes simultaneous
excitation of both pairs without an extra independent amplitude. For one
fragment the coefficients are \((1,t)\). See the
[correlation tutorial](../../docs/tutorial/ch07-correlation.md) for the
distinction between exponential CC and truncated configuration interaction.

[cc_size.py](cc_size.py) applies the nonzero entries of the Hamiltonian
directly. For \(y=Hc\), intermediate normalization gives \(E=y_0\).
The solver starts at \(t_F=-v_F/\max(\Delta_F,|v_F|)\), keeping the
initial magnitude at most one even for a small gap. It zeros \(y_i-Ec_i\)
on each local excitation. The dimer uses its own joint solve and reference row.

For each fragment the local equation reduces to
\(v_F+\Delta_F t_F-v_F t_F^2=0\). Both roots satisfy the residual
checks. For nonzero coupling the lower eigenvalue \(v_F t_F\) is negative,
so the solver rejects a solution unless each such amplitude has the
opposite sign to its coupling. A negative total energy alone can hide
an excited fragment.

SciPy 1.18.1 `optimize.root(method="hybr", tol=1e-12)` uses MINPACK
`hybrd` with a numerical Jacobian. If the solve fails, it restarts once
from the last iterate at the same tolerance. This handles stalls near
roundoff for weak couplings. Step convergence alone is insufficient.
The solution must be finite, the solver must succeed and every residual,
including the dimer's \(11\) row, must be at most \(10^{-12}\) Ha in magnitude.
Each residual evaluation takes constant work and space for these fixed
one- and two-amplitude problems. Total work scales with the number of evaluations.

## Independent check and negative control

[pin.py](pin.py) imports no CC code. It uses the lower root of
\(E^2-\Delta E-v^2=0\), evaluated as
\(-2v^2/(\Delta+\operatorname{hypot}(\Delta,2v))\), for each monomer.
For the dimer, NumPy 2.6.0 `kron` constructs
\(H=h_A\otimes I_2+I_2\otimes h_B\) and `linalg.eigvalsh` supplies
the lowest eigenvalue. The tensor products of monomer eigenvectors have
eigenvalues equal to the corresponding sums, so the lowest must be additive.
Dense diagonalization costs \(O(n^3)\) work and \(O(n^2)\) storage for \(n=4\).
No orbital or two-electron integral inputs are required.

[test_cc_size.py](test_cc_size.py) checks each CC energy against the oracle
and the absolute CC defect against zero within \(10^{-11}\) Ha. The oracle's
own defect must be within \(10^{-13}\) Ha. Relative tolerance is zero.
Cases include exchanged fragments, a vanishing coupling, unsigned input
and couplings differing by a factor of 20,000. A separate check supplies
an exact excited solution to exercise the ground-state rejection.

For the negative control the test removes \(11\) and diagonalizes the
remaining three-state block again. Deleting the coefficient while keeping
the same amplitudes would leave the reference row unchanged. The new
defect must be finite, exceed \(10^{-6}\) Ha in magnitude and fail the same
additivity assertion used for the full model.
