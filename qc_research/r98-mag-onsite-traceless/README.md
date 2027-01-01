# Recovering single-ion anisotropy from a fixed-axis Hamiltonian

For spin 1 the full complex Hamiltonian determines all five components of
a real symmetric traceless tensor. Spin ½ has zero sensitivity to them.
This CPU example assumes known Cartesian axes, descending magnetic quantum
number \(m=S,\ldots,-S\), and \(\hbar=1\). All tensor entries, Hamiltonians
and shifts use the same arbitrary energy unit. Eigenvalues alone lose the
orientation information.

## Reproduce

Run from the checkout root in the offline research environment.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-mag-onsite-traceless/pin.py
bash qc_research/check.sh r98-mag-onsite-traceless
```

The first command using Python prints a single JSON object with separate
real and imaginary arrays for the centered probes, centered mixed operator
and raw isotropic shift. The tests use the recorded values in
[test_onsite.py](test_onsite.py), including the complex mixed matrix in
radical form. The tests run independently of the pin.

## Forward map and inverse

For \(d=2S+1\), define

\[
H(D)=\tfrac12\sum_{ij}D_{ij}(S_iS_j+S_jS_i),\quad
H_c=H-\operatorname{tr}(H)I_d/d,\quad
D_0=D-\operatorname{tr}(D)I_3/3.
\]

Both entries of each off-diagonal pair contribute. Adding \(\lambda I_3\)
adds \(\lambda S(S+1)I_d\) to the raw operator, so centering removes the
isotropic part. The test checks shifts of 2 and 3/4 for a unit increment.

The CPU function `hamiltonians(spin, tensors)` maps a batch of shape
`(n, 3, 3)` to `(n, d, d)`. It builds the raising operator from
\(\langle m+1|S_+|m\rangle=\sqrt{S(S+1)-m(m+1)}\), uses its adjoint for
lowering, and forms the nine products once per batch. Dense work costs
\(O(d^3+n d^2)\). The five orthonormal probes in order are

- \(\mathrm{diag}(1,-1,0)/\sqrt2\) and \(\mathrm{diag}(1,1,-2)/\sqrt6\)
- \((E_{ij}+E_{ji})/\sqrt2\) for \(xy,xz,yz\).

Each column of \(A\) stacks the flattened real then imaginary entries of
one centered response. This preserves the real Frobenius inner product.
In the spin-1 Cartesian representation \((S_i)_{jk}=-i\epsilon_{ijk}\),
contracting the two alternating tensors gives
\(H=\operatorname{tr}(D)I_3-D\), hence \(H_c=-D_0\). Unitary changes
of basis preserve this inner product, so \(A^T A=I_5\) and all five
singular values are one. For the pinned target \(b\) from

\[
D=\begin{pmatrix}2&1&-2\\1&-3&3\\-2&3&1\end{pmatrix},
\]

the regression checks least squares against \(A^T b\) and reconstructs
every entry of \(D_0\) from the fitted probe coefficients. For spin ½,
\(\{s_i,s_j\}/2=\delta_{ij}I_2/4\), so the entire centered map vanishes.
Rank zero means no tensor can be identified, even if a minimum-norm solver
returns zero.

## Independent reference and precision

[pin.py](pin.py) takes \(s=\sigma/2\) from PySCF 2.15.1
(`pyscf/lib/numpy_helper.py`, `PauliMatrices`, with the normalization used
in `pyscf/scf/ghf.py`, `GHF.get_hcore`). It contracts \(D_{ij}s_i s_j\)
directly for spin ½. For spin 1 it contracts the products of
\(J_i=s_i\otimes I+I\otimes s_i\) in four dimensions before projecting
onto the triplet columns \(|↑↑\rangle,(|↑↓\rangle+|↓↑\rangle)/\sqrt2,|↓↓\rangle\).
Symmetry of \(D\) cancels the commutator. NumPy 2.6.0 supplies `kron`,
`einsum`, `linalg.svd` and the regression's `linalg.lstsq`.

For these order-one inputs the complex128 operators and float64 design
use an absolute tolerance of \(10^{-12}\) and zero relative tolerance.
Rank counts singular values strictly above \(10^{-12}\) and must match
exactly. This fixed-spin model assumes a pure quadratic Hamiltonian and
does not address noisy data or additional interactions.
