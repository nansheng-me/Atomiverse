# RI-MP2 near a metric cutoff

This CPU research example computes the real canonical closed-shell MP2
correlation energy in Hartree (Ha). The synthetic input isolates which
auxiliary modes survive a strict absolute cutoff. It assumes a symmetric
positive semidefinite metric, real double-precision arrays and a positive
occupied-to-virtual gap. It does not generate molecular integrals, validate
those physical assumptions or run SCF.

## Run from the checkout root

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-mp2-v2-ri-conditioning
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
import pin
from ri_conditioning import correlation_energy, ri_factors

f = ri_factors(pin.METRIC, pin.ROWS, 64 / 65536)
print(f.shape[1], correlation_energy(f, pin.OCC, pin.VIR))
PY
```

The pin prints one JSON record with three base cases and three perturbations.
The example prints rank 2 and approximately −0.00099519739825 Ha.

## Input and calculation

For $o$ occupied and $v$ virtual orbitals, row $ia=i v+a$ uses zero-based
indices. The unwhitened three-centre rows $B_{ia,P}$, auxiliary metric $M$,
orbital energies and cutoff $\tau$ are in Ha. Here $Q=H_4/2$ uses SciPy's
Hadamard ordering. Set $M=Q\,\mathrm{diag}(4,65/65536,63/65536,0)Q^T$
and $B=CQ^T$. Divide the columns of the following matrix by 8, 512, 512
and 1 respectively to obtain $C$.

```text
 1   2  -1  0
 2  -1   1  0
-1   1   2  0
 1   1  -2  0
```

The occupied energies are $(-1,-0.5)$ and the virtual energies are
$(0.25,0.75)$. NumPy's general SVD gives left vectors $U$ and singular
values $s$. Keep only $s_k>\tau$ before dividing. The resulting factors
$F_{ia,k}=(BU)_{ia,k}/\sqrt{s_k}$ have units of $\sqrt{\mathrm{Ha}}$.
For a positive semidefinite metric these left singular subspaces are the
metric eigenspaces. Thus $G=FF^T=B M_\tau^+ B^T$ is invariant under signs
and rotations within retained degenerate subspaces. An indefinite metric
would invalidate this argument.

$$
E_{\rm corr}=\sum_{ijab}
\frac{G_{ia,jb}(2G_{ia,jb}-G_{ib,ja})}
{\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b}.
$$

The CPU calculation views the factors as contiguous $(o,v,r)$ blocks for
rank $r$. Each $F_i F_j^T$ supplies a direct block and its transpose supplies
exchange. Swapping $i,j$ transposes the block and leaves the virtual sum
unchanged, so off-diagonal pairs count twice. For $m$ auxiliary functions,
work scales as $O(m^3+ovmr+o^2v^2r)$ for positive rank. Extra storage is
$O(m^2+ovr+v^2)$, with no full pair Gram matrix or doubles amplitudes.

## Independent checks

The dense pin uses SciPy 1.18.1 `scipy.linalg.pinvh` (`_basic.py`,
Hermitian eigensolver, absolute tolerance $\tau$, relative tolerance zero).
It forms the full $G$ and uses `math.fsum` over all ordered terms. The
strict projection follows PySCF 2.15.1 `pyscf/df/incore.py` (`_eig_decompose`).
The denominator, spin factors and exchange indices follow `pyscf/mp/mp2.py`
(`kernel`). The CPU path uses NumPy 2.6.0 `numpy.linalg.svd`
(`_linalg.py`, general matrix path).

For the exact pins, substitute $G_{xy}=\sum_{k:\lambda_k>\tau}
C_{xk}C_{yk}/\lambda_k$ into the ordered sum above and add the 16 rational
terms for each cutoff.

| Cutoff (Ha) | Rank | Exact correlation energy (Ha) |
| --- | --- | --- |
| 62/65536 | 3 | −429367667/213689548800 |
| 64/65536 | 2 | −1446689/1453670400 |
| 66/65536 | 1 | −43/114688 |

Tests require finite results, exact ranks, and absolute errors at most
$10^{-11}$ Ha per Gram entry and $10^{-12}$ Ha for energy, with zero
relative tolerance. At the middle cutoff, add the outer product of
$(1,-2,3,1)$ with column 3 of $Q$ divided by 16, or column 2 divided by 512
(zero-based). Both paths must preserve every integral and the energy.
Perturbing column 1 by the same 1/512 scale or admitting column 2 at the
lower cutoff must change the energy by more than $10^{-4}$ Ha. An exactly
diagonal case isolates equality at the cutoff from rounding in the rotated
metric. Modes within decomposition roundoff of the threshold can change
rank across numerical libraries.
