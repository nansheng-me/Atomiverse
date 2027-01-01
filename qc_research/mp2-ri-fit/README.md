# RI reconstruction of MP2 pair integrals

`ri_fit.reconstruct(three_center, metric)` takes real three-centre Coulomb
integrals $C$ of shape $(p,m)$ and a real auxiliary Coulomb metric $J$ of
shape $(m,m)$. It returns a dense float64 matrix of shape $(p,p)$ in Hartree
for atomic-unit inputs. Each axis follows the supplied pair order. To get
$(ia|jb)$ directly, supply only occupied–virtual rows, with $a$ varying
fastest within each $i$.

Run this example from the worktree root with the offline research environment.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/mp2-ri-fit "$py" -B - <<'PY'
from ri_fit import reconstruct

print(reconstruct([[2], [-1]], [[4]]))
# [[ 1.   -0.5 ]
#  [-0.5   0.25]]
PY
"$py" -B qc_research/mp2-ri-fit/pin.py
bash qc_research/check.sh mp2-ri-fit
```

## CPU method and limits

Factor $J=LL^T$ by Cholesky and solve $LB^T=C^T$ for every pair in one
triangular solve. The Gram matrix $BB^T=CJ^{-1}C^T$ gives the fitted
chemist's integrals. The work is $O(m^3+pm^2+p^2m)$ and dense storage is
$O(m^2+pm+p^2)$. Pair rows keep the auxiliary index contiguous so their
transpose supplies column-major right-hand sides.

This follows the positive definite path of PySCF 2.15.1 in
`pyscf/mp/dfmp2.py` (`_init_mp_df_eris_direct` and `_iter_ovov`).
The CPU function starts with transformed pair rows and stops before MP2
denominators and spin sums. It requires finite, nonempty inputs. It checks
metric symmetry exactly in the input array's dtype before conversion to
float64. Cholesky must succeed. There is no rank truncation or
regularization, and ill-conditioned metrics can lose accuracy.

## Independent check

The pin uses five real orbitals with the first two occupied. Distinct
pairs have zero-based indices $k=p(p+1)/2+q$ for $p\ge q$. Set
$u_k=(-1)^k(k+1)/32$ and $G_{kl}=\delta_{kl}(1+k/16)+u_ku_l$ in Ha.
The positive diagonal plus a positive semidefinite outer product gives
rank 15. PySCF's `ao2mo.restore(1, G, 5)` expands the packed values.
The slice `[:2, 2:, :2, 2:]` gives a rank-six principal block in
$(i,a,j,b)$ order, cross-checked against direct pair indices.

The test sets $S$ to the identity with $1/4$ on the first superdiagonal,
$C=GS$ and $J=S^TGS$. Invertibility of $S$ gives $CJ^{-1}C^T=G$.
This synthetic full-rank identity tests reconstruction independently of
auxiliary basis quality in molecules. The pin emits one JSON record
without a fit or metric solve. The tests compare all 225 packed entries
and all 36 entries from a separate six-row fit at absolute tolerance
$10^{-12}$ Ha and zero relative tolerance. Replacing $J$ with the identity
while keeping $C$ must fail that comparison by more than $10^{-6}$ Ha.
