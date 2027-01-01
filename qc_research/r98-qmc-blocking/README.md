# Blocking errors for correlated Monte Carlo samples

This standalone CPU example estimates the standard error (SE) of a mean
from ordered samples. It uses a dimensionless Gaussian chain to test the
effect of correlation. It assumes independent stationary replicas of the
same length and does not diagnose equilibration or choose a block size.

Run from the checkout root with the local research environment.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-qmc-blocking/pin.py
bash qc_research/check.sh r98-qmc-blocking
PYTHONPATH=qc_research/r98-qmc-blocking "$py" -B - <<'PY'
from blocking import blocking

q, single, pooled = blocking([[1, 3, 5, 7], [11, 13, 15, 17]], 2)
print(q, single, pooled)  # [4. 4.] 2.0 1.414213562373095
PY
```

## Estimator

Pass an $M\times n$ matrix of finite real numbers, one chain per row, time
last. A positive integer block size $b$ must divide $n$ and leave $K=n/b$
blocks with $K\ge 2$. For each row, average consecutive disjoint blocks to
get $Y_j$. The returned vector contains one estimate per row,

$$
Q = \frac{\sum_{j=1}^K (Y_j-\bar Y)^2}{K(K-1)}.
$$

The second result is the typical SE of one chain, $\sqrt{\mathrm{mean}(Q)}$.
The third is the SE of the grand mean over independent replicas, smaller
by $\sqrt M$. For the first example row the block means are 2 and 6, so
$Q=4$. Shifting the second row by 10 leaves its estimate unchanged.

Each integer or finite binary floating-point sample has an exact ratio
$u/d$ with $d$ a power of two. Choose $D=\max d$ separately for each row.
Sum the integers $u(D/d)$ within each block and subtract the first block
sum before converting to floating point. This preserves small differences
even when the sums exceed 64 bits, or when $2^{70}$ and $-2^{70}$ cancel
around a unit sample. The hexadecimal significand and binary exponent
$-\log_2 D$ encode each difference in the original units without having
to represent $D$ itself as a floating-point value.

Pass large integers in nested lists, integer arrays or object arrays.
For example, with `x = 2**60`, the two rows of
`blocking([[x, x+1], [float(x), float(x)]], 1)` give $Q=1/4$ and $0$.
Converting the input to a float64 array first loses the unit difference.
Python integers beyond the unsigned 64-bit range also work.

Divide each block sum difference by $n$ to get $Z_j=(Y_j-Y_1)/K$.
Compute $Q=K\,s^2(Z)$ with sample variance (`ddof=1`). The sum of squared
deviations of $Z$ is $(K-1)Q/K$, so it fits whenever $Q$ does.
For fixed sample precision the estimator takes $O(Mn)$ time and at
most $O(Mn)$ scratch space.

For an independent check, `dense_blocking` in `pin.py` uses Python
fractions for floating-point samples and exact integers for integer
samples. The dense matrix $K I-\mathbf 1\mathbf 1^T$ maps the exact block
sums to $n(Y_j-\bar Y)$. Divide by $n$ before squaring the deviations.
For two blocks of 4096 copies of $2^{52}$, increasing one sample by one
gives an SE of $1/8192$ even though the raw sums can round alike.

Both calculations use NumPy `longdouble` for each $Q$, the replica average and
its square root. Only the returned vector rounds each $Q$ to float64.
For example, with `x = 3 * 2.0**-538`, `blocking([[-x, x]], 1)` returns
`x` for both SEs even though $x^2$ lies between adjacent float64 values.
These checks assume at least 64
significand bits and a wider exponent range than float64. Each returned
$Q$ must fit in float64, even when the sum over replicas exceeds its range.
The reference costs $O(Mn+MK^2)$ arithmetic operations. The seeded
regression checks every $Q$ and both SEs with absolute tolerance
$10^{-15}$ and relative tolerance $10^{-13}$.

## Independent finite-chain reference

Start with $X_0\sim N(0,1)$ and independent standard normal draws $Z_t$.
For $|\rho|<1$, set $X_t=\rho X_{t-1}+\sqrt{1-\rho^2} Z_t$.
The marginal variance stays one. Each step multiplies covariance with
earlier draws by $\rho$, so $\Sigma_{ij}=\rho^{|i-j|}$. With $w_i=1/n$,

$$
V_n=\mathrm{Var}(\bar X)=w^T\Sigma w
=\frac{n+2\sum_{h=1}^{n-1}(n-h)\rho^h}{n^2}.
$$

Each signed lag occurs in $n-h$ pairs in each direction. Near $\rho=-1$
the diagonal and off-diagonal contributions nearly cancel. Group adjacent
samples into sums $P_j=X_{2j}+X_{2j+1}$. Each has variance $2(1+\rho)$
and $\mathrm{Cov}(P_j,P_{j+h})=(1+\rho)^2\rho^{2h-1}$ for $h\ge1$.
For odd $n$, include the final sample's unit variance and its covariance
$(1+\rho)\rho^{2h+1}$ with each pair, counting $h$ from zero backwards
from the last pair. This keeps the factor $1+\rho$ explicit.
The lag sum converts NumPy counts to Python integers and promotes narrow
floating-point correlations to at least float64 before arithmetic.

For the independent dense calculation, write $\rho=p/d$ exactly and scale
the first column by $S=d^{n-1}$. Starting at $S$, divide by $d$ and
multiply by $p$ at each lag. Every division is exact through lag $n-1$.
Sum the integer Toeplitz matrix and divide by $Sn^2$ once. This preserves
the small positive variance of a nearly alternating chain. The returned
covariance matrix rounds each entry to float64 separately. This reference
uses $O(n^2)$ additions on integers whose bit lengths grow with $n$.

The pin checks the dense Toeplitz quadratic form against this linear-time sum with
absolute tolerance $10^{-15}$ and relative tolerance $10^{-13}$ for
$n=1,2,7,64,512$ at each correlation below. In particular $V_1=1$ and
$V_2=(1+\rho)/2$. Only the small reference grid needs quadratic storage.
The pin prints both variances, $\sqrt{V_n}$ and the expected estimate
for every admissible block size.

Since $\bar Y=\bar X$, the expected sum of squared deviations is
$K(V_b-V_n)$. Thus $E[Q]=(V_b-V_n)/(K-1)$. Neighboring blocks can
remain correlated. For $n=512$ and $b=64$, the systematic variance bias
is distinct from fluctuations of the sampled estimate.

| $\rho$ | $V_{512}$ | Exact SE | $E[Q]/V_{512}-1$ |
| ---: | ---: | ---: | ---: |
| −0.6 | 0.0004900693893432617 | 0.02213751 | +2.919% |
| 0 | 0.001953125 | 0.04419417 | 0% |
| +0.6 | 0.0077838897705078125 | 0.08822636 | −2.940% |

## Regression and controls

Use one child stream of NumPy `SeedSequence(98)` per table row in order,
with $M=2048$ chains each. SciPy `lfilter` applies the recurrence separately
to each row with zero filter state. Only columns after the first receive
the innovation scale. The sample variance of the row means must agree
with $V_n$ within $5 V_n\sqrt{2/(M-1)}$.

Average each $b\times b$ tile of $\Sigma$ to form the covariance $C$ of
the block means. With $H=I-\mathbf 1\mathbf 1^T/K$, the centered Gaussian
vector has covariance $HCH$. Set $A=HCH/[K(K-1)]$. Then $Q$ is a sum of
independent squared standard normals weighted by the eigenvalues of $A$,
so $E[Q]=\mathrm{tr}(A)$ and $\mathrm{Var}(Q)=2\sum_{ij} A_{ij}^2$.

The sample mean of $Q$ must be within five standard deviations
$5\sqrt{\mathrm{Var}(Q)/M}$ of its expectation. The absolute relative
variance bias must be below 3% and the estimated single-chain SE within
5% of $\sqrt{V_n}$. Negative correlation must lower the SE below
$1/\sqrt n$ and positive correlation must raise it. On the same samples,
$b=1$ must fail the identical SE check for both correlated cases and pass
for independent draws. These thresholds apply to this grid and seed.
