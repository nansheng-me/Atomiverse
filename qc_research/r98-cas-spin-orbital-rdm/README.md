# Spin-orbital reduced densities for a fixed active space

This CPU research example evaluates a pure configuration-interaction state
in an ordered, orthonormal basis of $M$ spin orbitals. Supply a nonempty
mapping from occupation masks to finite real or complex amplitudes.
Bit zero denotes orbital zero. A mask with occupied indices $p_1<\cdots<p_N$
denotes $a^\dagger_{p_1}\cdots a^\dagger_{p_N}|0\rangle$.
Every mask must fit in $M$ bits and have the same population $2\le N\le M$.
Each mask stays paired with its amplitude regardless of mapping iteration order.
Missing masks have zero amplitude. A nonfinite squared norm or a deviation
from one larger than $10^{-12}$ raises `ValueError` before contraction.
The same error applies if an amplitude such as `10**309` overflows during
conversion to `complex128`.

## Run from the worktree root

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-cas-spin-orbital-rdm
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
from rdm import rdm12

one, two = rdm12(6, {7: 1/3, 25: 2j/3, 38: -2j/3})
print(one[0, 5], two[1, 2, 3, 4])
PY
bash qc_research/check.sh "$slug"
"$py" -B "qc_research/$slug/pin.py"
```

The state is $(|012\rangle+2i|034\rangle-2i|125\rangle)/3$.
Moving orbital 5 to 0 across two occupied modes gives $-2i/9$ for the
first printed entry. Replacing 34 with 12 gives $2i/9$ for the second.

## Convention and cost

`rdm12(modes, amplitudes)` returns two dimensionless complex128 arrays
of shapes `(M, M)` and `(M, M, M, M)` in input orbital order.

$$
\gamma_{pr}=\langle a_p^\dagger a_r\rangle,\qquad
\Gamma_{pqrs}=\langle a_p^\dagger a_q^\dagger a_s a_r\rangle.
$$

Insert the identity on the residual determinants after one or two removals.
The columns of $A$ are $a_p|\psi\rangle$ and those of $B$ are
$a_q a_p|\psi\rangle$ for $p<q$. Removing occupied positions $i<j$
(counting from zero) contributes signs $(-1)^i$ for the first removal
and $(-1)^{i+j-1}$ for the pair. Group rows by the remaining mask.
Then $A^\dagger A=\gamma$ and $B^\dagger B=P$, the unique-pair block
of $\Gamma$. Each exchange within a pair reverses the sign. Repeated
indices within a pair give zero.

For $D$ supplied masks, occupancy decoding examines $DM$ bits and
the two sorts group $K=D[N+\binom N2]$ removals in $O(K\log K)$ time.
With $R_1,R_2$ reached residual counts and $L=\binom M2$, contractions
cost $O(R_1 M^2+R_2 L^2)$. Storage including the dense output is
$O(DM+K+R_1 M+R_2 L+M^4)$. The quartic output limits practical active spaces.

## Independent reference and checks

The executable pin prints two JSON lines, for the determinant $|025\rangle$
and the correlated state above. Entries carry their indices, real part and
imaginary part. All omitted entries are zero. The tests compare both full
tensors to these PySCF 2.15.1 pins without importing the oracle.

Each physical mode occupies its own formal alpha orbital in sector $(N,0)$.
The empty beta sector preserves all mode labels in the spin trace.
In PySCF, `pyscf/fci/cistring.py` (`make_strings`, `gen_linkstr_index`)
orders the CI column and provides signed links shared by the four real calls.
For $c=x+iy$, `pyscf/fci/direct_spin1.py` supplies `make_rdm12` for
$xx,yy$ and `trans_rdm12` for $xy,yx$. Combine as
$xx+yy+i(xy-yx)$. With `reorder=True`, `pyscf/fci/rdm.py` removes the
one-body anticommutator term via `reorder_rdm`. The conversions are
`dm1.T` (ordinary transpose) and `dm2.transpose(0, 2, 1, 3)`.

Tests use absolute tolerance $10^{-12}$ and zero relative tolerance
for double-precision roundoff. They check finiteness, Hermiticity, both
exchanges, occupations in $[0,1]$, and

$$
\mathrm{tr}\,\gamma=N,\qquad \sum_{pq}\Gamma_{pqpq}=N(N-1),\qquad
\sum_q\Gamma_{pqrq}=(N-1)\gamma_{pr}.
$$

The tests reconstruct particle-particle $P$ and hole-hole $Q$ on unique
pairs, and particle-hole $G$ on all ordered pairs, from the returned arrays.
Each must be Hermitian with minimum eigenvalue at least $-10^{-12}$.
These are necessary conditions for representability. They cannot certify it.
Setting $P_{01,34}=P_{34,01}=1$ preserves the linear checks but makes
the corresponding principal minor $4/81-1<0$. A separate single-entry
defect checks sensitivity to exchange and contraction errors.
