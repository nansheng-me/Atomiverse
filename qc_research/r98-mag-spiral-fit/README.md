# Exchange shells from a spin spiral

This CPU research example fits a one-dimensional isotropic classical
Heisenberg model. Five q points can reproduce the entire sampled dispersion
while giving the wrong exchange shells. Seven points resolve all three
shells in this example.

## Replay

From the checkout root, use the same Python environment as the scoped runner.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-mag-spiral-fit/pin.py
bash qc_research/check.sh r98-mag-spiral-fit
PYTHONPATH=qc_research/r98-mag-spiral-fit "$py" -B - <<'PY'
import numpy as np
from spiral import fit_spiral

print(fit_spiral([-0.5, 0.375, 1.375, 4.5, 1.375, 0.375]))
# [ 1.25  2.   -0.75  0.5 ]
batch = np.array([[1.0, 4.0, 4.0], [4.0, 1.0, 1.0]])
print(fit_spiral(memoryview(batch)).tolist())
# [[3.0, 2.0], [2.0, -2.0]]
PY
```

Pass one energy series or a batch of shape `(..., N)` to `fit_spiral`.
A numeric `memoryview` preserves its buffer shape.
The final axis must cover exactly $q_m=2\pi m/N$ in order, starting at
$m=0$ and ending at $N-1$. Omit the duplicate endpoint. Only energies are
supplied, so the caller must ensure the sampling and ordering. The function
rejects masked points even in nested sequences such as a deque of rows,
complex or nonfinite energies, and empty series. It compares integer pairs
exactly and checks floating-point pairs for
$|E(q)-E(-q)|\le 10^{-12}$ meV/site before narrowing precision.
An asymmetric pair raises `ValueError` even when subtracting its finite
energies would overflow under strict NumPy error handling.
The last output axis contains the effective constant followed by the folded
shells through $\lfloor N/2\rfloor$. All leading dimensions are preserved.

## Model and inversion

Take unit spacing and unit spins $S_i=(\cos iq,\sin iq)$. Count one forward
bond per shell per site. Positive exchange favors parallel spins. With
periodic indices, $C$ in meV/site and $J_r$ in meV/bond, the energy is

$$
E(q)=C-\frac{1}{L}\sum_{r=1}^{R}J_r\sum_{i=0}^{L-1}S_i\cdot S_{i+r}
    =C-\sum_{r=1}^{R}J_r\cos(rq).
$$

The second equality follows from the cosine difference identity on a
commensurate chain. For the normalized discrete Fourier transform
$F_k=N^{-1}\sum_m E(q_m)e^{-ikq_m}$, each cosine contributes two exponentials.
The mean of $e^{i(r-k)q_m}$ is one when $r=k$ modulo $N$ and zero otherwise.
Consequently each shell folds to $k=\min(r\bmod N,N-(r\bmod N))$.

- At zero, $\mathrm{Re}\,F_0$ is $C$ minus all exchanges folding to zero.
  A uniform energy shift changes only this constant.
- At $0<k<N/2$, the folded exchange is $-2\,\mathrm{Re}\,F_k$.
- At even Nyquist, the two terms coincide. Use $-\mathrm{Re}\,F_{N/2}$.
  For $N=6$ this recovers $J_3=0.5$ meV/bond.

Exchanges folding to the same positive index add. Individual shells are
identifiable only given a range bound $R\le\lfloor N/2\rfloor$.

## Numerical precision

The fit checks the input before transforming it. For ordinary energies it
batches contiguous rows in a normalized real FFT using NumPy's `longdouble`.
The decision is per row. With $A=\max_m |E_m|$ and
$d=1+\lfloor\log_2 N\rfloor$, the fit estimates the rounding scale as
$A\max(16d\,\epsilon_{\rm longdouble},2\epsilon_{\rm float64})$.
This allows for several operations per FFT stage and for doubling the
interior bins. This estimate serves as a heuristic for choosing precision.
Rows with a rounding estimate above $10^{-12}$ meV/site use a direct cosine projection with wider
arithmetic. The same rule applies to all mesh lengths.

Two examples show why the original samples matter. Set $a=2^{54}$.

- For $[b,a,0,a,0,a]$ with $b=3\cdot2^{-14}$ the alternating background
  has only a constant and a Nyquist term. The impulse at zero gives
  $J_1=J_2=-b/3$. Forming $a+b$ first can lose the entire impulse even
  when no offset has been subtracted.
- For $[b,a,-a,-a,a]$ with $b=5\cdot2^{-14}$ the opposite pairs cancel,
  leaving $C=b/5$. Adding $b$ to a large term first can return zero.

For the direct projection, write each binary sample as $p_m/D$ with a
common power-of-two denominator per row, using `as_integer_ratio()`.
For the largest magnitude in the selected rows, choose $e$ such that
$2^{e-1}\le A_{\max}<2^e$ and set $P=e+64$. The fit uses one cosine
table for these rows,

$$
w_j=\operatorname{round}(2^P\cos(2\pi j/N)),\qquad
\mathrm{Re}\,F_k\simeq
\frac{\sum_m p_m w_{mk\bmod N}}{ND2^P}.
$$

Python integers accumulate the numerator and apply the shell factor
($1$, $-2$ or $-1$) exactly. Before division the fit compares its absolute
value with the largest finite float64 times $ND2^P$. Equality is valid.
For example, on the mesh $[-a,b,b]$ with $a$ equal to the float64 maximum,
$J_1=2(a+b)/3$ reaches the limit at $b=a/2$. The next larger float64
value of $b$ gives an exchange outside the range even though rounding
would return $a$.

Independently rounded cosines can spoil exact cancellation. On seven
points, $[-3a,a/2,\ldots,a/2]$ gives $C=0$ and all three exchanges
equal to $a$, since the six nonzero angles have cosine sum $-1$ for
each shell. This example needs a CPU with a wider exponent range in
`longdouble` than in float64.

When the integer numerator is within $2\sum_m |p_m|$ of either bound
(one table unit per sample, doubled), the fit tests equality exactly.
Let $f$ be the shell factor and $L=\pm aND$ the signed bound before
table scaling. At $z=\exp(2\pi i/N)$ equality means

$$
f\sum_m p_m(z^{mk}+z^{-mk})-2L=0.
$$

This integer polynomial vanishes at one primitive root if and only if
it vanishes at all of them, by irreducibility of the cyclotomic polynomial.
Multiplying by $1-z^d$ for each proper divisor $d$ of $N$ removes all
nonprimitive roots from the test. The product then vanishes at all $N$
roots exactly when every coefficient modulo $z^N-1$ is zero. Each factor
takes one cyclic difference, for $O(N\tau(N))$ integer operations per
ambiguous coefficient, where $\tau(N)$ counts divisors. If equality fails,
the fit doubles $P$ and repeats the projection until the rounding interval
excludes the bound. It reuses the refined table for subsequent projections.

For correctly rounded weights the table quantization contributes at most
$2^{-64}$ meV/bond after doubling. The weights at zero and at the half
turn are exact.
To generate the table, the fit starts near $z=\exp(2\pi i/N)$ using
`math.cos` and `math.sin`. It refines $z$ with
$z\leftarrow z+z(1-z^N)/N$ in `decimal` arithmetic. The update fixes the
root and has zero derivative there, so the error decreases quadratically
near the root. Successive powers of $z$ supply the cosines. Guard digits
cover rounding in the recurrence.

For $B$ series with $W$ wide rows the arithmetic cost at fixed precision
is $O((B-W)N\log N+WN^2)$ with $O(BN)$ storage. Wide rows include large
constant offsets. The result is float64. A coefficient outside its finite
range raises `ValueError`, and the spacing between large representable
coefficients can exceed the absolute test tolerance.

Python integers on opposite sides of $2^{63}$ can round to the same float64.
When NumPy infers a floating type for a sequence, the fit reads the original
values in extended precision for the symmetry check and inversion.
For example, with `b = 2**63`, `fit_spiral([b - 2, b + 1, b + 1])` yields
$J_1=2$ meV/bond. Resolving unit differences across this boundary requires
at least 64 bits of significand in NumPy's `longdouble` on the CPU.
Pass the integers directly. A float64 array may have already lost the difference.

## Independent check and failure case

`pin.py` prints one JSON record per mesh. It contracts explicit spins with
their periodic neighbors on $L=3N>2R$ sites using `roll` and `einsum`.
This keeps both neighbors distinct even at $N=3$. The input is
$(C,J_1,J_2,J_3)=(1.25,2,-0.75,0.5)$. The pin checks the rank of
$[1,-\cos q,-\cos 2q,-\cos 3q]$ using `lstsq(rcond=1e-12)`. On rank loss
it discards the minimum-norm solution and refits through $\lfloor N/2\rfloor$.
The bond sum costs $O(NLR)$ and the dense solve costs $O(N(R+1)^2)$ for
these meshes. Neither is needed for inversion.

| N | Full design rank | Identifiable fit, constant first |
|---|---|---|
| 8, 7, 6 | 4 | 1.25, 2, −0.75, 0.5 |
| 5 | 3 | 1.25, 2, −0.25 |
| 4 | 3 | 1.25, 2.5, −0.75 |
| 3 | 2 | 0.75, 1.25 |

At $N=8$ the FFT also returns a zero fourth shell. At $N=5$, shells two
and three have identical sampled cosines. The test requires the assertion
that the recovered shells equal the originals to fail, even though every
sample agrees. At the held-out $q=\pi$ the folded fit predicts 3.5 meV/site.
Direct alternating spins give 4.5 meV/site, recovered by the seven-point fit.

This ambiguity is deterministic mesh aliasing. Imposing a shorter physical
range on a resolved mesh would instead introduce systematic model truncation.
The tests allow roundoff with zero relative tolerance and absolute tolerance
$10^{-12}$ in the stated units for energies, symmetry and coefficients.
Ranks are exact. There is no stochastic sampling.

NumPy 2.6.0 references are `numpy/fft/_pocketfft.py` (`rfft`, `_raw_fft`,
normalization and Nyquist) and `numpy/linalg/_linalg.py` (`lstsq`, rank and
minimum-norm solutions).
