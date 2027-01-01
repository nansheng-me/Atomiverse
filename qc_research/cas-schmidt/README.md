# Schmidt ranks and discarded weight across spatial orbitals

Use `schmidt(state, cut, caps)` to estimate how much of a pure active-space
state a bond of dimension χ would discard. This CPU calculation takes
coefficients in an orthonormal, ordered spatial-orbital basis. Each tuple
lists sites from left to right. The local codes are 0 for empty, 1 for α,
2 for β and 3 for double occupancy (α then β). Supply amplitudes with signs
already in this site order. A CI array with α strings on rows and β strings
on columns would split the spins if decomposed directly.

All tuples must have the same length L and the same total (Nα, Nβ), even
for explicit zeros. Omitted amplitudes are zero. Supply a mapping from
occupations to finite real or complex scalars with at least one nonzero
coefficient. Each occupation stays paired with its amplitude regardless
of how the mapping iterates over keys. The left side contains the
first `cut` sites, with 0 < cut < L. Caps are nonnegative integers and may
repeat. The function returns the uncapped numerical rank and a list of
discarded weights in cap order.

## Run from the worktree root in Bash

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/cas-schmidt "$py" -B - <<'PY'
from fractions import Fraction

from schmidt import schmidt

state = {(1, 0, 2, 0): 3, (0, 1, 0, 2): 1, (3, 0, 0, 0): 2}
rank, weights = schmidt(state, 2, [0, 1, 2, 3])
print(rank, weights)

pair = {(1, 2): Fraction(1, 4), (2, 1): Fraction(3, 4)}
print(schmidt(pair, 1, [1]))  # Rank 2, discarded weight 1/(1 + 9) = 0.1.
PY
```

The three entries occupy different rows and columns. Their normalized
squared singular values are (9, 4, 1)/14, giving rank 3 and weights
[1, 5/14, 1/14, 0]. A single retained value across the entire cut keeps
9/14. Keeping one in each spin sector would also retain 4/14.

## Method and limits

Scale by the largest absolute real or imaginary component before dividing
by the Euclidean norm. This avoids overflow even for finite real and
imaginary parts whose combined magnitude exceeds float64 range. Extended
precision is retained through scaling. For `fractions.Fraction` amplitudes
and Python integers beyond NumPy's integer range, the calculation keeps
real components exact until it forms scaled ratios, then converts them
to double precision. For fractions with NumPy integer components, it
converts the numerator and denominator to Python integers before comparison
and division so that cross products cannot overflow. For example, amplitudes
`10**500` and `3 * 10**500` on `(1, 2)` and `(2, 1)` give rank 2 and weight 0.1
at cut 1 and cap 1. Relative amplitudes below double precision's
representable range can still round to zero.

Reshape the normalized coefficients into M with left configurations
on rows and right configurations on columns. The reduced density matrix
is MM†, so its eigenvalues are the squared singular values of M. In
descending singular-value order, using zero-based indices,

```text
rank = count(s_i > 1e-12)
w(χ) = sum_{i >= χ} s_i² / sum_i s_i²
```

By the truncated SVD theorem, w is the squared norm lost before
renormalizing the best rank-at-most-χ approximation. The rank cutoff
never clips the tail. At a degeneracy the retained vectors can vary
while the weight stays fixed.

Each left spin count fixes the complementary right count. Permuting
rows and columns therefore gives independent blocks plus zero rows and
columns. The CPU path forms each occupied block in Fortran order using
float64 or complex128 and calls SciPy's `scipy/linalg/_decomp_svd.py`
`svd` with the values-only `gesvd` driver. The union of block spectra
contains every nonzero singular value. Sorting once and summing squares
from smallest to largest gives all global tails without subtracting
nearly equal numbers.

For D supplied entries, blocks of shape m × n, S total block singular
values and C caps, the work is O(DL + Σ mn min(m,n) + S log S + C).
Storage is O(DL + max(mn) + S + C). Large occupied blocks can still be
exponential in L. Rank near the threshold is sensitive to rounding.
This calculation takes a given state and performs no orbital optimization
or wavefunction solve.

## Reproduce the checks

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/cas-schmidt/pin.py
bash qc_research/check.sh cas-schmidt
```

The independent reference fills all 4^L complex128 coefficients, normalizes
the tensor and reshapes it in C order to 4^cut by 4^(L−cut). NumPy's
`numpy/linalg/_linalg.py` `svd` uses the values-only `gesdd` path. It
checks unit squared norm to 1e-12 and sums each tail separately. Use this
replay for small, moderately scaled inputs. The regression checks the
reference and CPU calculation against the frozen output in
`test_schmidt.py` with exact ranks, finite weights, absolute tolerance
1e-12 and zero relative tolerance. A separate analytic check uses 1e-38
absolute tolerance for weights of order 1e-24.

The following isolated negative control must exit 1 with
`discarded weight mismatch` at χ = 1. The scoped suite checks that
failure and also rejects a corrupted rank.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/cas-schmidt "$py" -B -m unittest test_schmidt.TestSchmidt.faulty_per_sector
```
