# How much of a GW pole sum survives FP32?

This CPU experiment isolates rounding in the real diagonal correlation
self-energy at zero broadening. It starts with synthetic spectral poles.
It omits screening, momentum integration and quasiparticle iteration. It
does not measure a GPU or predict the reduction order of a device kernel.

## Run from the worktree root

The first command after setup prints independent pins as JSON Lines. The
scoped check prints the same cases with the three results and their
absolute errors in Ha. The test summary goes to standard error.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research "$py" -B qc_research/gpu-precision/pin.py
bash qc_research/check.sh gpu-precision
```

To compare the two orders directly, use the same shell.

```bash
PYTHONPATH=qc_research:qc_research/gpu-precision "$py" -B - <<'PY'
import numpy as np
from precision import ordered_sigma

delta = 2.0**-26
e = [[-1, -4, 1], [-1, 1, -4]]
r = [[1, 4 * delta, 1], [1, 1, 4 * delta]]
print(ordered_sigma(0, e, r, dtype=np.float32))                          # 0, delta
print(ordered_sigma(0, e, r, dtype=np.float32, accumulator=np.float64))  # delta, delta
print(ordered_sigma(0, e, r))                                           # delta, delta
PY
```

## Observable and arithmetic

For pole energies $E$ in Ha, frequency $\omega$ in Ha and residues $R$ in
Ha², the returned value per row is

$$
\Sigma_c(\omega)=\sum_{j:R_j>0}\frac{R_j}{\omega-E_j}.
$$

The [GW fixture](../fixtures/gw/gw.py) defines $R=2d^2$ in `poles` and
returns this observable first in `correlation`. An occupied state gives
$E=\epsilon-\Omega$ and an empty state gives $E=\epsilon+\Omega$.
This agrees with PySCF 2.15.1 `pyscf.gw.gw_exact.get_sigma_element` for
diagonal real amplitudes of squared magnitude $R$ at $\eta=0$.

Pass matching real finite arrays of energies and nonnegative residues,
with poles along the last axis. A scalar frequency or an array broadcastable
to the leading shape selects one frequency per row. Zero residues contribute
zero even at resonance. Active poles at distances up to and including
$10^{-12}$ Ha are rejected both before and after rounding. Overflow raises
a floating-point error.

[ordered_sigma](precision.py) rounds the frequency, energies and residues
directly to the term dtype. For example, an extended-precision residue just
above $1+2^{-24}$ rounds up to $1+2^{-23}$ in FP32. An intermediate FP64
conversion can put it on the midpoint, where FP32 rounds down to one.

Mixed Python sequences can also lose integer bits during FP64 type
inference. For $b=2^{55}$, the integer $x=b+2^{31}+1$ rounds up to
$b+2^{32}$ in FP32. Converting it through FP64 drops the final bit and
rounds the tie down to $b$. To preserve the original values, the calculation
reads sequences that would infer FP64 into NumPy `longdouble` from the
original elements. This requires a platform with at least 64 significand
bits in `longdouble`. Arrays retain their supplied precision. Bits already
lost when constructing an array cannot be recovered.

For example, `ordered_sigma(b + 2**32, [x, 0.0], [1, 0], dtype=np.float32)`
raises `ValueError` at the active pole, just as it does with an integer
zero. With energies $(-b,b)$ and residues `[x, float(b)]` at zero frequency,
the FP32 result is exactly $2^{-23}$ Ha.

The calculation subtracts and divides in the term dtype, then
uses `np.add.accumulate` along the contiguous pole axis. The running sum
rounds after every addition in the selected accumulator dtype. A general
reduction can group terms differently. Work and temporary storage are
$O(BP)$ for $B$ rows of $P$ poles. The original inputs are left intact.

## Independent checks

At zero frequency choose $E=(-1,-4,1)$ and $R=(1,4\delta,1)$. The terms
are $1,\delta,-1$. Negating the energies reverses the sign of the result.
Moving the middle pole and its residue to the end cancels the unit terms
first. The [pin script](pin.py) also solves
$\operatorname{diag}(\omega-E)x=R$ on active poles in FP64 and sums the
entries of $x$. Each entry is one pole contribution. This dense reference
uses $O(P^3)$ work and $O(P^2)$ storage per case. Both it and the fixture
must agree with the signed analytic answer within **2e-15 Ha**, with zero
relative tolerance. The same bound applies to FP64 and to the predicted
outputs of the lower-precision runs. Absolute errors are evaluated in FP64
even when the reference is zero.

| Case | FP32 | FP32 terms with FP64 accumulation |
| --- | --- | --- |
| Exact cancellation or $\delta=2^{-20}$ | Exact in either order | Exact |
| $\delta=2^{-26}$ in the middle | Zero for both signs | Signed residual |
| $\delta=2^{-26}$ last | Signed residual | Signed residual |
| $E=(-1,1)$ and $R=(1+2^{-26},1)$ | Zero | Zero |

The FP32 spacing above one is $2^{-23}$. Round-to-nearest loses the small
middle term at the first addition. In the final case the input residue
already rounds to one, so widening the accumulator cannot recover the
signal. The [regression](test_precision.py) requires each lost FP32 result
to be zero, its absolute error to exceed **1e-8 Ha**, and the strict
reference comparison to raise an assertion. These bounds apply to the
constructed dyadic cases only.
