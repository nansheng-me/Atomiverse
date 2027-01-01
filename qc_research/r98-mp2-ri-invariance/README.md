# Auxiliary rotations in an RI-MP2 pair fit

This offline CPU example checks the retained auxiliary rank and the fitted
Coulomb integrals before any MP2 denominators or spin sums. Run from the
checkout root in the prepared research environment.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-mp2-ri-invariance/pin.py
bash qc_research/check.sh r98-mp2-ri-invariance
```

The pin prints one JSON record with the models, package versions, reference
matrices in Hartree, ranks and absolute tolerances. The runner discovers five
tests. No product build, accelerator or sibling research module is needed.

## Why the fit is invariant

Let $C$ have one row per ordered pair in the chosen packing and one column
per auxiliary. For a real positive semidefinite metric $J$, the observable is
$G_\tau=C J_\tau^+ C^T$, retaining only eigenvalues $\lambda>\tau$.
For orthogonal $Q$, use $J'=Q^T J Q$ and $C'=C Q$. Every retained eigenspace
rotates by $Q^T$, so $(J')_\tau^+=Q^T J_\tau^+ Q$. The two orthogonal
products cancel in the Gram matrix and the retained dimension stays fixed.
Individual factors can change signs or mix within a degenerate space.

In [the CPU tests](test_ri_invariance.py), `fitted_pairs(J, C, ..., cutoff=...)`
returns the auxiliary rank and a tuple of Gram matrices, one per input block.
It factors the metric once. For a positive definite full fit it solves
$L B=C^T$ with $J=LL^T$ in batches of pair columns. With a cutoff it forms
$B=\operatorname{diag}(\lambda_r^{-1/2})V_r^T C^T$ using only retained modes.
Both paths return $B^T B$. With $m$ auxiliaries, rank $r$ and $p$ pairs,
factorization costs $O(m^3)$ and each block costs $O(rmp+rp^2)$, with $r=m$
for Cholesky. Only the dense SVD reference constructs a pseudoinverse.

The tests use the identity and a product of consecutive overlapping Givens
rotations with cosine 3/5 and sine 4/5. They check orthogonality and metric
skew to $10^{-14}$ entrywise before mirroring the lower triangle. In each
basis [the oracle](pin.py) uses SciPy 1.18.1 `linalg/_basic.py` function
`pinv(atol=1e-7, rtol=0, return_rank=True)`. For these metrics the singular
values equal the eigenvalues. Each fit must agree with both the SVD in its
own basis and the fixed reference below, with zero relative tolerance.

## Reference cases

- **Five orbitals, two occupied.** For lower-triangle rows $k=0,\ldots,14$,
  set $u_k=(-1)^k(k+1)/32$, $G=\operatorname{diag}(1+k/16)+uu^T$,
  and $S=I+N/4$ with ones on the first superdiagonal of $N$ and zeros elsewhere.
  With $C=GS$ and $J=S^TGS$, invertibility gives $CJ^{-1}C^T=G$.
  PySCF 2.15.1 `ao2mo/addons.py` function `restore(1, G, 5)` expands the
  fourfold packing. Its slice `[:2, 2:, :2, 2:]` agrees with rows
  `[3, 6, 10, 4, 7, 11]` on both axes, virtual index fastest. Fit these
  rows separately before contraction. Both algorithms keep rank 15 and the
  selected Gram has rank 6. All 225 packed and 36 selected entries must
  agree within $10^{-12}$ Ha.
- **H₂ at 1.4 bohr, STO-3G.** Each H has two unit-coefficient auxiliary
  s functions with exponents 1 and $1+2^{-14}$ in inverse square bohr.
  PySCF `df/addons.py` function `make_auxmol` supplies the auxiliary basis.
  Use `int2c2e` for $J$ and `df/incore.py` function `aux_e2` with `int3c2e`
  and `s2ij` for $C$ in order (00, 10, 11). The same module's
  `cholesky_eri(decompose_j2c="eig", lindep=1e-7)` invokes `_eig_decompose`.
  It discards eigenvalues near $1.53\times10^{-9}$ and $3.38\times10^{-9}$
  and retains two near 6.27 and 44.0. All nine entries must agree with
  the resulting Gram within $10^{-11}$ Ha.

## Cutoff and controls

At $\tau=0.25$ an unrotated diagonal metric with entries 16, $\tau$,
the next float above $\tau$, and zero must retain just the first and third.
For identity pair data the diagonal reciprocals on those axes and zeros
elsewhere are exact targets to $10^{-14}$ in model units.

Rotating only $C$ breaks the full fit by more than $10^{-6}$ Ha.
A separate two-mode control uses $\delta=2^{-30}$, unit diagonal and
off-diagonal $1-\delta$, with $C=(1+\sqrt\delta,1-\sqrt\delta)$.
The symmetric and antisymmetric projections have squared lengths 2 and
$2\delta$ and eigenvalues $2-\delta$ and $\delta$. Truncation gives rank
one and $2/(2-\delta)$ within $10^{-12}$ model units. A full solve adds
$2\delta/\delta=2$ and must miss by more than one. Both controls must
produce finite results and fail the corresponding numerical comparison.

Discarding positive modes introduces a deterministic difference from the
full fit. Numerical residuals here measure agreement at the same cutoff.
There is no sampling error. These small examples establish neither the
accuracy of a finite auxiliary basis for general molecules nor MP2 energies.
