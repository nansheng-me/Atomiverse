# Natural occupations of a two-electron singlet

Use `natural_occupations(A)` to obtain descending spatial occupations in
electrons and the spatial one-particle entropy in nats. This standalone CPU
example takes the wavefunction as input. It does not solve a Hamiltonian,
optimize orbitals or associate any bond length with a state.

Run from the checkout root with the research interpreter.

```bash
source <(grep '^py=' qc_research/check.sh)
d=qc_research/r98-cas-v2-natural-occupations
PYTHONPATH="$d" "$py" -B - <<'PY'
from occupations import natural_occupations
import numpy as np

a = np.array([[-12, 84], [84, 37]]) / 125
n, entropy = natural_occupations(a)
print(n, entropy)  # [1.28 0.72] and about 0.6534181947937017 nats
PY
"$py" -B "$d/pin.py"
bash qc_research/check.sh r98-cas-v2-natural-occupations
```

## Convention and calculation

For $m$ orthonormal spatial orbitals, put all alpha orbitals before all beta
orbitals. The coefficient $A_{ij}$ multiplies
$a^\dagger_{i\alpha} a^\dagger_{j\beta}|0\rangle$. An open-shell singlet
of weight $c$ contributes $c/\sqrt{2}$ to each of $A_{ij}$ and $A_{ji}$.
Supply a nonempty real symmetric square matrix of finite numbers. The
float64 calculation checks symmetry to absolute tolerance $10^{-12}$ and
$|\sum_{ij} A_{ij}^2-1|\leq 5\times10^{-13}$, allowing for the factor of
two in the trace. Invalid inputs raise `ValueError`. No rescaling is applied.

Summing over the spectator electron for each spin gives

$$
D_{pq}=\sum_\sigma\langle a^\dagger_{q\sigma}a_{p\sigma}\rangle
=(AA^T+A^TA)_{pq}.
$$

After validation we project onto the singlet with $B=(A+A^T)/2$.
For skew noise $K=A-B$, the spin sum is $2BB^T+2KK^T$. The terms linear
in $K$ cancel. Using $2AA^T$ directly would retain those terms and could
split degenerate occupations even within the symmetry tolerance.
The projected density $2BB^T$ has occupations $n_i=2s_i(B)^2$,
which sum to two for a normalized singlet.
NumPy's `svd(compute_uv=False)` computes the singular values directly
in $O(m^3)$ time and $O(m^2)$ space, avoiding the squared condition number
of the Gram matrix. With $p_i=n_i/2$, the entropy is
$S=-\sum_i p_i\ln p_i$ with $0\ln 0=0$. Orthogonal changes of spatial
basis preserve the spectrum even when individual eigenvectors are arbitrary.

## Independent checks

The executable `pin.py` emits one JSON object with the input matrices,
densities, occupations, entropies and tolerances. Each nonzero determinant
occupies bits $i$ and $m+j$. The pin removes an occupied bit and creates
one of the same spin, counting occupied lower bits before each operation
for the two fermionic signs. It looks up the resulting bra and adds the
signed coefficient product to $D_{pq}$. For $k$ nonzero coefficients this
requires $2km$ substitutions. It checks symmetry and trace before
`eigvalsh`, then checks the occupation bounds $[0,2]$. It keeps the raw
eigenvalues for comparison and treats roundoff-sized negative values as
zero only in the entropy, computed with `math.fsum` and `math.log`.

The independent offline replay uses PySCF 2.15.1 with one electron per
spin. In `pyscf/fci/direct_spin1.py`, `make_rdm1(A, m, (1, 1))` sums the
spin densities from `make_rdm1s`. The signed links in
`pyscf/fci/cistring.py` (`gen_linkstr_index`) drive the contractions in
`pyscf/fci/rdm.py` (`make_rdm1_spin1`). Following `cas_natorb` in
`pyscf/mcscf/casci.py`, diagonalizing $-D$ and negating the eigenvalues
gives descending occupations. Entropy is a separate calculation. The
standalone tests use NumPy 2.6.0 and the standard library.

- A single occupied pair gives $(2,0)$ and zero entropy. Spreading that
  pair over three orbitals adds a zero occupation.
- Rotate $\mathrm{diag}(0.8,-0.6)$ by $RAR^T$ with
  $R=[[3,-4],[4,3]]/5$. The reference density has diagonal
  $(0.9216,1.0784)$ and off-diagonal $0.2688$. Sorting the diagonal
  preserves the trace but misses each occupation by $0.2016$ electron.
  The negative control requires an error above $0.1$ electron.
- Rotating $\mathrm{diag}(1,-1)/\sqrt{2}$ or using the localized
  open-shell singlet gives $D=I$, $(1,1)$ and $S=\ln 2$.
- The two-orbital dissociation model uses signed pair amplitudes
  $\sqrt{1/2+\delta}$ and $-\sqrt{1/2-\delta}$ for $\delta=10^{-2},10^{-4},0$.
  The occupations are $1\pm2\delta$. Binary entropy approaches $\ln 2$
  from below. At $10^{-4}$ it is $0.6931471605599452$ nats, about
  $2\times10^{-8}$ nats below the limit.

All density, trace, occupation and entropy comparisons use zero relative
tolerance and $10^{-12}$ absolute tolerance on these small float64 cases.
