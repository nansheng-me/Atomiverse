# Schmidt truncation at the center of an eight-spin chain

This CPU example measures the deterministic energy bias from a single
density-matrix truncation. It uses exact diagonalization of a spin model.
It performs no DMRG sweeps, orbital optimization or stochastic sampling.

Run from the checkout root in the offline research environment. The first
Python process prints the independent reference as JSON. The second prints
the retained rank, absolute energy, energy error and discarded probability.

```bash
slug=r98-cas-dmrg-truncation
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$py" -B qc_research/r98-cas-dmrg-truncation/pin.py
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
from schmidt import RANKS, solve

result = solve()
for rank, energy, weight in zip(RANKS, result.energies, result.discarded, strict=True):
    print(rank, energy, energy - result.ground_energy, weight)
PY
bash qc_research/check.sh "$slug"
```

## Model and calculation

Number the open spin-½ chain from 1 to 8, with site 1 the most significant
bit and a set bit denoting spin up. With ℏ = 1 the Hamiltonian is

\[
H=\sum_{i=1}^7 J_i\,\mathbf S_i\cdot\mathbf S_{i+1},
\qquad J_{\rm odd}=1,\quad J_{\rm even}=0.7.
\]

Energies use the strong bond as the unit. Cut the weak bond between sites
4 and 5 for the bipartition, keeping it in the Hamiltonian. In the 70
four-up basis states, aligned pairs contribute \(+J_i/4\) and opposite
pairs contribute \(-J_i/4\) on the diagonal. Flipping both opposite bits
gives a matrix element \(J_i/2\). Exchange preserves the number of up spins.

`schmidt.solve()` diagonalizes this sector, scatters its ground vector
into the 256-state basis and reshapes it into a real 16 by 16 matrix
\(C=U\,\mathrm{diag}(s)V^T\) with the left spins indexing rows.
For each \(\chi=1,4,7,16\) it computes

\[
Y_\chi=\sum_{j=1}^\chi s_j u_j v_j^T,\quad
w_\chi=\sum_{j>\chi}s_j^2,\quad
\psi_\chi=\mathrm{vec}(Y_\chi)/\|Y_\chi\|_F,\quad
E_\chi=\psi_\chi^T H\psi_\chi .
\]

The returned state columns follow `RANKS` order. The calculation checks
leakage before taking the four-up rows for one matrix product across ranks.
The rank-one state loses about 0.03767 probability and raises the energy by
about 0.05892. At full rank it recovers the ground energy of −3.166703656283401.

## Independent reference and checks

`pin.py` builds each full-space bond by Kronecker products with identities.
For two spins the swap operator \(P\) has eigenvalues −1 on the singlet and
+1 on triplets. The script checks the spectrum of \(P/2-I/4\) against
\((-3/4,1/4,1/4,1/4)\). It requests the lowest two eigenpairs to check
the ground-state gap and residual without imposing a spin sector.

The leading eigenvectors \(Q\) of \(CC^T\) span the leading left singular
subspace because its eigenvalues are \(s_j^2\). A gap at the cutoff makes
the projector unique. The reference sums the omitted eigenvalues and
evaluates the Rayleigh quotient of \(QQ^TC\) in the full basis.
Orthogonality gives \(1-|\langle\psi_0|\psi_\chi\rangle|^2=w_\chi\)
for the exact ground state \(\psi_0\). Rayleigh–Ritz gives \(E_\chi\ge E_0\).

All calculations use float64. Absolute tolerances are \(10^{-11}\) for
energies and eigenpair residuals and \(10^{-12}\) for probabilities,
norms, leakage and fidelity, with zero relative tolerance. The excitation
gap and each partial density cutoff gap must exceed \(10^{-8}\) in their
respective units. The regression rejects an unsquared tail and an energy
computed without normalization at rank one.

The dense sector solve costs \(O(D^3)\) time and \(O(D^2)\) storage for
\(D=70\). The independent solve replaces \(D\) with 256. Both use one
\(O(d^3)\) decomposition with \(d=16\) and \(O(d^2\chi+D^2)\) work per
rank for reconstruction and energy. The dense dimensions grow exponentially
with chain length.

The pins use NumPy 2.6.0 `kron` in `numpy/lib/_shape_base_impl.py` and
SciPy 1.18.1 `eigh` in `scipy/linalg/_decomp.py` (DSYEVR). The sector
calculation uses NumPy `eigh` and `svd` in `numpy/linalg/_linalg.py`
(DSYEVD and DGESDD).
