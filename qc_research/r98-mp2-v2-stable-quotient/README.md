# Signed MP2 contributions in binary64

This self-contained CPU example evaluates one real term per broadcast element.
Pass `stable_quotient(v, w, d)` three real float64 scalars or arrays in Hartree.
It returns a new NumPy array in Hartree, with a zero-dimensional result for
scalar inputs. The iterator broadcasts strided and scalar inputs up to NumPy's
array rank limit (64 axes in NumPy 2). From the worktree root, run

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/r98-mp2-v2-stable-quotient "$py" -B - <<'PY'
import math
import numpy as np
from quotient import stable_quotient

big = 2.0**900
v = np.array([big, math.ulp(0.0), -big])
terms = stable_quotient(v, big, big)
print(math.fsum(terms).hex())  # 0x0.0000000000001p-1022 Ha
PY
```

## Observable and limits

For real canonical restricted MP2, PySCF 2.15.1 forms occupied–virtual gaps,
broadcasts their sums and contracts a slice of amplitudes with the direct and
exchanged integrals. See `pyscf/mp/mp2.py` lines 33–79 (`kernel`) and
`pyscf/lib/numpy_helper.py` lines 1157–1224 (`direct_sum`). Combining the two
contractions gives

\[
d=(\epsilon_i-\epsilon_a)+(\epsilon_j-\epsilon_b),\quad
v=(ia|jb),\quad w=2v-(ib|ja),\quad q=vw/d.
\]

Here the caller supplies all three operands. The routine applies no further
spin factor, exchange subtraction, threshold or absolute value to the result.
It computes neither integrals nor a full correlation energy. Complex orbitals,
orbital selection, summation and device execution are outside its scope.

Inputs must have native float64 dtype after NumPy array conversion
(`TypeError` otherwise). A nonfinite input, either sign of zero denominator
or incompatible shapes raise `ValueError`. Both signs of nonzero subnormal
denominators are valid. A result that rounds to infinity raises
`OverflowError` for the whole call. With IEEE round-to-nearest, ties-to-even
and gradual underflow, the three sign bits combine by XOR, including for
exact and rounded zeros.

## Range handling

If every input magnitude lies in \([2^{-340},2^{340}]\), the product lies
in \([2^{-680},2^{680}]\) in magnitude and division gives a magnitude between
\(2^{-1020}\) and \(2^{1020}\). The two NumPy operations can safely reuse
the output buffer. Otherwise, contiguous blocks use `frexp` to write
\(x=m_x2^{e_x}\) and evaluate

\[
q = (m_v m_w / m_d)\,2^E,\qquad E=e_v+e_w-e_d.
\]

For nonzero terms the mantissa ratio has magnitude between 1/4 and 2.
For \(-1020 < E < 1023\), `ldexp` restores the scale exactly. Zero factors
keep their IEEE signs. Outside that interval, a rounded mantissa can turn
a finite result into infinity or a small nonzero result into a halfway tie.
For these nonzero terms only, `Fraction.from_float` recovers exact operands
and Python rounds the rational quotient once by integer division (CPython
3.12, `fractions.py` lines 292–303, 742–767 and `numbers.py` lines 308–316).

The work is linear in input and output sizes for fixed binary64 precision.
Validation uses a temporary magnitude array per operand. The scaled path
uses bounded block storage and incurs extra integer work per boundary term.

## Independent checks

```bash
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-mp2-v2-stable-quotient/pin.py
bash qc_research/check.sh r98-mp2-v2-stable-quotient
```

The standard-library pin prints one JSON object. Inputs in `v, w, d` order,
outputs and residuals use hexadecimal float strings. Nonfinite inputs use
string labels, and rejected cases say `invalid` or `overflow`.
`Decimal.from_float` converts each synthetic binary64 value exactly.
Each coefficient needs fewer than 770 decimal digits, so a 2048-digit
context holds its product with another coefficient exactly. Separate floor
and ceiling contexts bound the division and accumulate cancellation cases
before binary64 conversion. Different rounded endpoints fail the pin.
Exact cancellation counts as numerical zero. Individual zero signs matter.

The tests require bit agreement on the exact and boundary pins. General
normal results allow two representable steps for the rounded multiplication
and division, with no absolute error floor. Negative controls show why
multiplying or dividing first can lose a representable result. Ordinary
left-to-right addition also loses the \(2^{-1074}\) Ha contribution between
opposite \(2^{900}\) Ha terms. The tests check `math.fsum` on every permutation,
on opposite terms and on adjacent normals. These terms are individually
representable. Accurate summation cannot recover information already lost
when rounding an arbitrary term.
