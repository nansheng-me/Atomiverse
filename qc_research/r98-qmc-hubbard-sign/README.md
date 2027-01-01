# Signed Hubbard weights on a square and a triangle

The square has a particle–hole symmetry that pairs the two spin determinants.
An odd cycle breaks that argument. Of all 512 three-slice fields on a triangle,
12 have a negative product. Taking its absolute value loses these signs.

## Run from the research checkout root

```bash
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
dir=qc_research/r98-qmc-hubbard-sign
"$py" -B "$dir/pin.py"
bash qc_research/check.sh r98-qmc-hubbard-sign
PYTHONPATH="$dir" "$py" -B - <<'PY'
from hubbard_sign import field_weights

triangle = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
rows = [[1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
w = field_weights(triangle, [rows])
print(w.spin_sign[0], w.sign[0], w.logabs[0])
PY
```

The CPU function takes a symmetric 0/1 adjacency matrix with zero diagonal
and a batch of Ising fields shaped `(batch, 3, sites)`. Each row lists sites
in graph order, earliest time first. The result gives `spin_sign` and
`spin_logabs` in columns (+, −), with `sign` and `logabs` for the product.
Logs are natural. A zero determinant gives sign zero and log magnitude −∞.
This fixed-field calculation uses float64 and exactly three slices. It does
no sampling. Near a singularity, roundoff can still affect the sign.

## Observable

Use the repulsive interaction $U(n_\uparrow-1/2)(n_\downarrow-1/2)$, zero shifted chemical
potential, $K=-tA$, $L=3$, $\Delta\tau t=\ln 2$ and $\Delta\tau U=2\ln(65/16)$.
The discrete spin decoupling has $\cosh \lambda=\exp(\Delta\tau U/2)$, hence $\lambda=\ln 8$.
Omit the common positive factor $[\exp(-\Delta\tau U/4)/2]^{NL}$. For each spin,

$$
T=2^A,\quad D_{\sigma,l}=\mathrm{diag}(8^{\sigma s_l}),\quad
P_\sigma=(TD_{\sigma,L})\cdots(TD_{\sigma,1}),\quad
d_\sigma=\det(I+P_\sigma),\quad W=d_+d_-.
$$

## Scaled three-slice determinant

Writing $B_l=TD_{\sigma,l}$, keep the three slices separate in

$$
M=\begin{pmatrix} I & 0 & B_3 \\ -B_1 & I & 0 \\ 0 & -B_2 & I \end{pmatrix}.
$$

Eliminating the last two block rows leaves $I+B_3B_2B_1$ with unit
pivots, so $\det M=d_\sigma$. Forming that product explicitly can lose
the identity contribution and even reverse the sign.

For each eigenvalue $a$ of $A$, set the eigenvalues of $R$ and $RT$ to
$2^{-\max(a,0)}$ and $2^{\min(a,0)}$, respectively. Both are bounded by one.
NumPy's `linalg.eigh` supplies the shared eigenbasis. Left multiplication
of each block row by $R$ replaces $I$ by $R$ and $B_l$ by $(RT)D_{\sigma,l}$.
This keeps large kinetic factors out of the matrix. Since $\det R>0$,
stacked `linalg.slogdet` gives each spin sign directly. Add
$3\ln(2)\sum_a\max(a,0)$ to each log magnitude to undo the scaling.
For $B$ fields and $N$ sites the dense factorization costs $O(B(3N)^3)$
with $O(B(3N)^2)$ storage.

## Particle–hole pairing

On the square (01, 12, 23, 30), $J=\mathrm{diag}(1,-1,1,-1)$ gives
$JKJ=-K$ and $JTJ=T^{-1}$. Since $J$ commutes with the diagonal factors,
inverse transpose preserves the factor order and gives $P_-=JP_+^{-T}J$.
With $S=\sum_{li}s_{li}$ and $\mathrm{tr}\,K=0$ we have
$\det P_+=8^S$, so $d_-=8^{-S}d_+$ and $W=8^{-S}d_+^2\ge0$.
This allows zero and permits two negative determinants.

## Independent exact trace

[The pin](pin.py) uses the spinless occupation basis of size $M=2^N$.
For $H=\sum_{ij}A_{ij}c_i^\dagger c_j$, a hop to an empty site changes
two bits and picks up $(-1)^k$ for the $k$ occupied sites strictly between
them. This is the sign convention of PySCF 2.15.1
`pyscf/fci/cistring.py`, `cre_des_sign`. The pin needs only Python and NumPy.

The kinetic transfer $E=2^H$ follows by interpolation on sums of occupied
one-body levels.

- Square levels $(2,0,0,-2)$ give sums $0,\pm2$ and
  $E=(32I+30H+9H^2)/32$.
- Triangle levels $(2,-1,-1)$ give $E=(20I+14H)/12$ for one particle,
  $(17I+7H)/12$ for two and $I$ for zero or three.

Trace the chronological product of $E\,\mathrm{diag}(8^{\sigma s_l\cdot n})$
over all occupations $n$. In each particle sector this represents the
corresponding exterior power of $P_\sigma$. The traces sum to $\det(I+P_\sigma)$.
No determinant or pairing assumption enters the pin.

With denominator $m$, subtract each slice's minimum exponent before scaling
columns of $mE$. The exponent range is $N$, so the pin checks
$M(\lVert mE\rVert_{\infty}8^N)^3<2^{63}$ before integer matrix products and
trace contraction. Python fractions restore the powers of eight and $m^3$
before multiplying spins. Dense trace work costs $O(BM^3)$ for three slices.

## Regression criteria

[The tests](test_hubbard_sign.py) check every spin and product sign exactly,
require finite logs on both decks and use absolute log tolerance $10^{-10}$
with zero relative tolerance. All 4,096 square fields satisfy exact rational
pairing and the same tolerance on $\ln|d_+|-\ln|d_-|-\lambda S$. The minimum
weight is $139858796529/262144$. Neither cycle has a zero weight.

For edges 01, 12, 20 the example above gives
$d_+=15597088011/16777216$, $d_-=-123388299/4096$ and
$W=-1924498159030583289/68719476736$. The test checks these fractions
and opposite spin signs, then requires the square nonnegativity assertion
to fail on the computed triangle weight.

On the complete bipartite graphs $K_{m,m}$ with $m=15,50$, uniform
$+1$ fields commute with $T$. The two sublattice sums give levels
$\pm m$, and the remaining $2m-2$ levels vanish. Each determinant is
a product of positive factors $1+2^{3a+9\sigma}$. The regression sums
their logs with `logaddexp` and checks both spin signs, the product sign
and all three log magnitudes at the same tolerance.
