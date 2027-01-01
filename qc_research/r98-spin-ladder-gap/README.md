# Spin gap of an open two-leg ladder

This CPU research example uses labeled spins of size ½ on rungs
$r=0,\ldots,L-1$ and legs $a=0,1$. Set $\hbar=1$ and use the
antiferromagnetic rung exchange $J_\perp=1$ as the energy unit. With
$j=J_\parallel/J_\perp$, the open ends give

$$
H/J_\perp = \sum_r \mathbf S_{r,0}\cdot\mathbf S_{r,1}
+ j\sum_{r=0}^{L-2}\sum_{a=0}^1
\mathbf S_{r,a}\cdot\mathbf S_{r+1,a}.
$$

The gap is $\Delta=E_{\min}(M=1)-E_{\min}(M=0)$, where $M=\sum S^z$.
The parity operator $P$ exchanges the two legs on **every** rung at once.
A single rung exchange need not commute with the leg interaction.

## Run from the checkout root

Use the offline interpreter chosen by the scoped runner. The first Python
command solves one ladder. The second prints one JSON record per dense
reference, including the library versions. The last command runs the tests.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
dir=qc_research/r98-spin-ladder-gap
PYTHONPATH="$dir" "$py" -B -c 'from ladder import Ladder
s = Ladder(4).solve(0.10)
print(s.gap, s.ground.parity, s.triplet.parity)'
"$py" -B "$dir/pin.py"
bash qc_research/check.sh r98-spin-ladder-gap
```

For four rungs at $j=0.10$ the gap is about $0.9247311076$ and the
parities are $+1,-1$. Reuse the same `Ladder(L)` for a sweep of `solve(j)`.
Each level reports its energy, parity expectation and two residual norms.

## Two independent calculations

* **Fixed magnetization.** In [ladder.py](ladder.py), bit $2r+a$ is one
  for spin up. The $L+M$ up spins give $d=\binom{2L}{L+M}$ basis states.
  An equal pair contributes $1/4$ on the diagonal. An opposite pair
  contributes $-1/4$ and a matrix element $1/2$ to its flipped partner.
  Binary search finds partners in the sorted basis. Each sector stores
  the global swap permutation and separate rung and leg sums in CSR format.
  For $b=3L-2$ bonds, assembly takes $O(bd\log d)$ work. Storage and a
  matrix-vector product cost $O(bd)$, and applying $P$ costs $O(d)$.
  SciPy's `eigsh` requests one smallest algebraic Ritz pair with tolerance
  $10^{-12}$ and a seeded start without imposed parity. A one-state sector
  uses its scalar entry directly.
* **Full space.** [pin.py](pin.py) embeds one-rung and adjacent-rung blocks
  using NumPy `kron`. Each bond is
  $S^z\otimes S^z+(S^+\otimes S^-+S^-\otimes S^+)/2$.
  The oracle sums embedded $S^z$ for $M$ and takes the tensor product of
  four-state swaps for $P$. It reuses both exchange matrices across the
  coupling grid. Group the full basis by diagonal $M$ and diagonalize
  $P$ in each group. For each resulting orthonormal basis $U_{M,p}$,
  use `numpy.linalg.eigh` on $U_{M,p}^T H U_{M,p}$. Both symmetries
  commute with $H$, so the union of these spectra gives the full spectrum.
  For $D=4^L$ the work is at most $O(D^3)$ and storage is $O(D^2)$.

  Check that the ground state is unique with $M=0$. For the first
  excitation, require $M=-1,0,1$ with common parity and energies within
  $10^{-11}$ of the lowest excited energy. Nearby triplets can fall in
  this same window. At nonzero coupling take the lowest excited state
  in each contributing $(M,p)$ block. At zero coupling count all $L$
  copies per magnetization. Check each selected state against the full
  $H$, $M$ and $P$ operators.

## Checks and limits

For a dimer, $\mathbf S_1\cdot\mathbf S_2=(S_{\rm total}^2-3/2)/2$
gives an antisymmetric singlet at $-3/4$ and symmetric triplets at $1/4$.
At $j=0$ this gives $E_0=-3L/4$, $\Delta=1$ and parities
$(-1)^L,(-1)^{L-1}$. The tests check these energies and gap for
$L=1,2,3,4$ to $10^{-12}$. For $L=2,3,4$ and $j=0.05,0.10$ they compare
both energies and the gap to stored and recomputed dense pins to $10^{-10}$.
All tolerances are absolute.

For normalized $v$, the bounds on $\|Hv-Ev\|_2$, the parity expectation
error and $\|Pv-pv\|_2$ for parity $p=\pm1$ are $10^{-10}$. The swap
squares to the identity exactly and $\max|HP-PH|\le10^{-12}$. Removing
one leg's exchange at $L=3$, $j=0.10$ must fail the same commutator check.

There is no sampling error. In first order a single triplet hops between
neighboring rungs with amplitude $j/2$ from the two leg bonds. The shifts
are $j\cos[n\pi/(L+1)]$ for $n=1,\ldots,L$. The lowest mode switches
from $n=L$ for $j>0$ to $n=1$ for $j<0$, giving
$\Delta/J_\perp=1-|j|\cos[\pi/(L+1)]+O(j^2)$.
The omitted terms are perturbative error, separate from eigensolver
residuals. The pins describe small open ladders and give no thermodynamic
extrapolation.

For two rungs the singlet block in the rung-singlet pair and the two
triplets coupled to spin zero has diagonal entries $-3/2,1/2-j$ and
off-diagonal magnitude $\sqrt{3}|j|/2$. The one-triplet block has
diagonal $-1/2$ and hopping $j/2$. Near $j=0$ their lower eigenvalues
are $E_0=-(1+j)/2-\sqrt{1-j+j^2}$ and $E_1=-(1+|j|)/2$. The tests
check both signs down to $|j|=10^{-12}$ with absolute tolerance $10^{-14}$.
