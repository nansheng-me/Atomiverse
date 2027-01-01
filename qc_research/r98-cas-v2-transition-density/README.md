# One-particle transition density in a three-orbital active space

This CPU research example evaluates the dimensionless matrix
\(T_{pq}(L,R)=\langle L|a_q^\dagger a_p|R\rangle\).
The row is the annihilated mode. A transition between different states can
be asymmetric even when its trace vanishes.

## Run

From the worktree root in Bash with the offline research environment active, run

```bash
slug=r98-cas-v2-transition-density
dir=qc_research/$slug
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH="$dir" "$py" -B - <<'PY'
import numpy as np
from transition_density import transition_density

a, b, c = np.eye(9)[[0, 6, 2]].reshape(3, 3, 3)
left = (a + b) / np.sqrt(2)
right = (a - b + 2*c) / np.sqrt(6)
t = transition_density(left, right)
print(t)
print(t[:3, :3] + t[3:, 3:])  # spatial sum
PY
"$py" -B "$dir/pin.py"
bash qc_research/check.sh "$slug"
```

The function accepts finite real or complex CI arrays of shape `(3, 3)` and
returns a `complex128` array of shape `(6, 6)`. It preserves the input phases
and normalization. This example assumes a common orthonormal basis and fixed
populations of two α and one β electrons. It does not solve for CI states.

## Determinants and signs

Mode order is α0, α1, α2, β0, β1, β2 with α0 in the least significant bit.
Rows of each CI array have α masks 3, 5, 6 (occupied pairs 01, 02, 12).
Columns have β masks 1, 2, 4 (occupied orbitals 0, 1, 2). The combined
mask is the α mask plus eight times the β mask.

For each ket determinant \(J\), remove an occupied \(p\) to give \(K\),
then insert a vacant same-spin \(q\) to give \(I\). Reinsertion at \(p\)
counts the diagonal. Changing spin would leave the sector, so both
spin-flip blocks vanish. With \(b_p(J)\) the count of occupied bits below
\(p\), each connected term contributes

\[
T_{pq} \mathrel{+}= (-1)^{b_p(J)+b_q(K)} L_I^* R_J .
\]

The CPU code tabulates these links once and sums their contributions with
`numpy.add.at` so repeated indices accumulate. For \(D\) determinants,
\(m\) spatial orbitals and spin populations \(n_\sigma\), the number of
terms is \(K_{\rm links}=D\sum_\sigma n_\sigma(m-n_\sigma+1)\), here 63.
Each evaluation uses \(O(K_{\rm links}+m^2)\) work and storage.

## Independent checks

In the example, A, B, C are |01;0⟩, |12;0⟩, |01;2⟩. The double substitution
D is |12;2⟩. For the normalized orthogonal pair
\(L=(A+B)/\sqrt{2}\), \(R=(A-B+2C)/\sqrt{6}\), the two blocks are

\[
T_\alpha=\frac{1}{\sqrt{12}}
\begin{pmatrix}1&0&-1\\0&0&0\\1&0&-1\end{pmatrix},
\qquad
T_\beta=\frac{1}{\sqrt{12}}
\begin{pmatrix}0&0&0\\0&0&0\\2&0&0\end{pmatrix}.
\]

The executable pin prints one JSON record with inputs, mode and determinant
order, library versions, and separate real and imaginary entries.

- The dense oracle uses NumPy `kron` in descending mode order. Each
  annihilator has identity above its mode, |0⟩⟨1| there and diag(1, −1)
  below it. Selecting nine input columns leaves all 64 output rows so that
  removing an electron is allowed. Applying all six matrices to both states
  gives rows \(U_X[p,:]=a_p|X\rangle\). Their overlaps yield
  \(T=U_R U_L^\dagger\). The full operators grow exponentially with mode
  count, which limits this check to small spaces.
- For real states PySCF 2.15.1 supplies the blocks and spatial sum through
  `pyscf/fci/direct_spin1.py` functions `trans_rdm1s` and `trans_rdm1`.
  The pin checks `cistring.make_strings` order and reuses
  `cistring.gen_linkstr_index` tables across pairs. The kernels
  `FCItrans_rdm1a/b` in `pyscf/lib/mcscf/fci_rdm.c` accumulate creation
  first. `make_rdm1_spin1` in `pyscf/fci/rdm.py` transposes the result.
  Only the pin command requires PySCF.

The tests use zero relative tolerance and absolute tolerance \(10^{-12}\)
for roundoff in the short sums. They check full entries, the spatial sum,
single and double substitutions, the adjoint under state exchange,
the phase factor \(e^{i(\theta-\phi)}\) for bra and ket phases
\(\phi,\theta\), and \(\mathrm{tr}\,T=3\langle L|R\rangle\).
A transposed matrix passes the trace check and fails the entry check.
