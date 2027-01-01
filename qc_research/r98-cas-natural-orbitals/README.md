# Natural orbitals of a CAS(2,3) Hubbard triangle

Two natural orbitals of the symmetric triangle have the same occupation.
Any orthonormal pair spanning their plane is valid. Compare the projector
onto that plane to check whether a change of basis preserves the state.

## Run on CPU

From the worktree root in the offline research environment, run the example,
print the independent JSON reference, then run the scoped tests.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-cas-natural-orbitals
d=qc_research/$slug
PYTHONPATH="$d" "$py" -B - <<'PY'
import numpy as np
from natural_orbitals import solve

for delta in (0.0, 0.4):
    state = solve(delta, np.eye(3))
    print(delta, state.energies, state.occupations)
    for rank, projector in state.blocks():
        print(rank, projector)
PY
"$py" -B "$d/pin.py"
bash qc_research/check.sh "$slug"
```

`solve(delta, basis)` takes the site-0 offset in hopping units and a real
orthogonal 3 × 3 matrix whose columns are the new orbitals in site coordinates.
It raises `ValueError` before constructing the Hamiltonian if the basis has
the wrong shape, contains complex or nonfinite entries, or any entry of
$Q^T Q$ differs from the identity by more than $10^{-12}$.

It returns the two lowest energies, the normalized ground-state CI matrix,
the spin-summed density, descending occupations and the corresponding
natural-orbital columns in the supplied basis. At zero offset the block
ranks are 1 and 2. At 0.4 all three occupations are distinct.

## Dense calculation

Sites 0, 1 and 2 are orthonormal. There is one electron of each spin and
no frozen core. With $J$ the all-ones matrix, the site Hamiltonian has
$h=I-J+\mathrm{diag}(\delta,0,0)$ and the only nonzero chemist integrals
are $(ii|ii)=5$. For a basis $Q$, set $h'=Q^T h Q$ and
$B_{i,pq}=Q_{ip}Q_{iq}$. Row $i$ gives the overlap of a doubly occupied
site with each product determinant (alpha index $p$, beta index $q$).
The interaction sums the outer products of these rows. Thus the full
nine-dimensional Hamiltonian is

$$
H=h'\otimes I + I\otimes h' + 5 B^T B .
$$

This Gram product avoids transforming a four-index tensor. With $m$ sites
and one electron per spin it costs $O(m^5)$ operations. Dense diagonalization
costs $O(m^6)$ time and $O(m^4)$ storage. Reshape the lowest eigenvector
with beta varying fastest to obtain $C$. Tracing out each spin in turn gives

$$
D_{pq}=\sum_\sigma\langle a^\dagger_{q\sigma}a_{p\sigma}\rangle,
\qquad D=CC^T+C^TC .
$$

Diagonalizing $-D$ keeps the largest occupation first and costs $O(m^3)$.
Group occupations within $10^{-10}$ of each block's first value and form
$P=V V^T$ from its columns. Both $D$ and $P$ transform as $Q^T(\cdot)Q$.
The tests use the identity and $Q=G_{01}(0.37)G_{12}(-0.61)$, with angles
in radians and plane rows $(\cos t,-\sin t)$ and $(\sin t,\cos t)$.

## Independent checks

At $\delta=0$, $C=(2J-I)/\sqrt{27}$ has unit Frobenius norm and satisfies
$hC+Ch^T+5\,\mathrm{diag}(\mathrm{diag}\,C)=-3C$. Every entry is positive.
The hopping graph is connected, so the Perron theorem applied to a sufficiently
large scalar shift of $-H$ makes this the unique ground state. The uniform
vector and its orthogonal plane have CI eigenvalues $5/\sqrt{27}$ and
$-1/\sqrt{27}$. Hence $D=2C^2$ has occupations $(50,2,2)/27$ and projectors
$J/3$ and $I-J/3$.

The pin uses PySCF 2.15.1. In `fci/direct_spin1.py`, `FCISolver.kernel`
calls `kernel_ms1` with two roots, no guess, `pspace_size=9` and
`davidson_only=False`. The full string space uses `make_hdiag`, `pspace`
and `FCIpspace_h0tril` in `lib/mcscf/fci_contract.c` before `FCIBase.eig`.
For the rotated basis, `fci/addons.py` applies determinant minors through
`transform_ci_for_orbital_rotation`, equivalent here to $Q^T C Q$.
In both bases `make_rdm1` sums spin contractions using signed links from
`fci/cistring.py` and `make_rdm1_spin1` in `fci/rdm.py`. The sign convention
for diagonalizing the density follows `cas_natorb` in `mcscf/casci.py`.

The ground gap must exceed one hopping unit. Absolute errors may reach
$10^{-12}$ for energies and occupations, with zero relative tolerance.
Frobenius limits are $10^{-12}$ for densities and $10^{-10}$ for projectors.
The tests allow a rotation inside the doublet and require a projector error
above 0.8 when its site vectors are reused in the rotated basis.

These are floating-point tolerances. This CPU example has no sampling error
or CI truncation within the specified real three-site model. It does not
estimate the accuracy of that model for a molecule or a larger lattice.
