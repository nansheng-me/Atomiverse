# Neutral coupled-cluster response of a Hubbard dimer

This CPU research example applies the real CC singles and doubles Jacobian
and its transpose in a fixed sector with one alpha and one beta electron.
It covers all three neutral excitations in that sector. The two sites,
integrals and reference determinant are fixed. The example assumes real
amplitudes and directions and does not solve for amplitudes iteratively.

## Run from the worktree root

Use the local Python environment selected by the research runner. The pin
prints one JSON record. The example applies both actions at the ground root.

```bash
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -B qc_research/r98-cc-response/pin.py
"$py" -B - <<'PY'
import sys
sys.path.insert(0, "qc_research/r98-cc-response")
import pin
from response import Response

h, energies, t = pin.full_ci()
response = Response(t)
print(response.right(pin.V))
print(response.left(pin.W))
PY
bash qc_research/check.sh r98-cc-response
```

Pass one amplitude triple to `Response` as a vector of shape `(3,)` or
a column of shape `(3, 1)`. Other shapes raise `ValueError`.
Each action accepts a length-three vector or a `(3, n)` array of direction
columns and returns the same shape in Hartree. Amplitudes and direction
columns are promoted to at least float64 before arithmetic. Real values in
object arrays are converted to float64 so that even boxed integers can sum
beyond their input type's range. Wider floating-point array dtypes retain
their precision. The first print gives
approximately `[0.73500423, -2.67000846, 0.52047467]`.

## Coordinates and analytic action

In Hartree, the site energies are −0.5 and 0.5, the hopping is
`k = −0.8` and the only nonzero two-electron integrals are
`(00|00) = (11|11) = U = 1.5`. In alpha-major order
`|00>, |01>, |10>, |11>`, the diagonal energies are `(A, 0, 0, B)`
with `A = 2h00 + U` and `B = 2h11 + U`. Each one-site hop contributes k.

Let `t = (x, y, z)` denote the beta single, alpha single and connected double.
The excitations commute and `T³ = 0`, so the coefficients of
`exp(T)|00>` are `(1, x, y, z + xy)`. Applying H, then
`I − T + T²/2`, and retaining the three excited rows gives

```text
R1 = k(1 + z − x²) − Ax
R2 = k(1 + z − y²) − Ay
R3 = (A + B)xy + [B − A − 2k(x + y)]z

    [ −A − 2kx       0               k                 ]
J = [  0            −A − 2ky         k                 ]
    [ (A+B)y − 2kz  (A+B)x − 2kz    B − A − 2k(x+y)   ]
```

`Response` evaluates the five amplitude-dependent entries once.
`right` contracts the rows with v and `left` contracts the columns with w.
The sums for J31 and J32 and each output component use the same scaling
rule. Write each nonzero product as `(m₁ m₂) 2^e`, where each factor has
mantissa magnitude in [0.5, 1) and e is the sum of its two binary exponents.
For each sum in each direction, let E be the largest such exponent.
Subtract `max(0, E + 2 − maxexp)` from the exponents before summing and
restore that power of two afterward. The two spare bits allow up to three
products to add before cancellation. A zero product never sets the scale.

Since `|m₁ m₂| ≥ 1/4`, a shifted exponent below `minexp + 2` could push
a product into the subnormal range. Add those terms at their original scale
after restoring the larger sum. Here minexp and maxexp are the common
floating-point type's exponent limits. Coefficients and final results must
fit that type. Ordinary rounding and cancellation errors still apply.
Both actions cost O(n) for n directions, with constant stored coefficients and
O(n) output. Dense exponentials occur only in the reference.

## Independent checks

The pin uses PySCF 2.15.1 `pyscf/fci/direct_spin1.py`
(`pspace`, `make_hdiag`) with all four addresses in order.
`cistring.py` converts addresses with `addrs2str`, and
`lib/mcscf/fci_contract.c` supplies `FCIpspace_h0tril` for the lower
triangle. SciPy 1.18.1 `scipy/linalg/_decomp.py` (`eigh`) diagonalizes
this Hamiltonian once. Dividing the ground vector by its nonzero first
component gives `(1, x, y, d)`, hence `z = d − xy`.

SciPy `scipy/linalg/_matfuncs.py` (`expm`) evaluates the excited entries
of `exp(−T) H exp(T)|00>` directly. For real u, the imaginary part of
`R(t + i ε u)` divided by ε gives Ju up to O(ε²). Differentiating
`wᵀR` along each axis gives the components of Jᵀw. These projections
use no complex conjugation. Both steps (1e−20 and 1e−12) must agree with
each other and with the analytic actions on the coordinate axes and
on `v = (1, −2, 0.5)`, `w = (−0.25, 0.75, 1)`. The unequal singles at
`t = (0.21, −0.13, 0.09)` expose exchanges hidden at the ground root.

The overflow check applies Jᵀ to `(0.5, 0.5, 0.4)` and J to
`(0.5, 0.5, −0.25)` at the ground root, each multiplied by 1e308.
It divides the vector and batch results by 1e308 before comparing them
with the complex-step actions on the original directions.

Two analytic checks separate direction scaling from coefficient overflow.
At `t = (0, −1.25, 1e308)`, J33 vanishes, and multiplying J31 or J32 by
1e−20 gives 1.6e288 even with a 1e308 entry elsewhere in the direction.
At `t = (7e307, 0, −5e307)` and with the singles exchanged, the two
off-diagonal entries in the last row are −8e307 and 1.3e308 in opposite
orders. Their sum is 5e307. The tests compare these results after dividing
by 1e288 and 1e308, respectively.

At the root, the first column of the transformed H is `(E0, 0, 0, 0)`.
Commuting excitations make the derivative of the transformed H a commutator
with each excitation operator. Projecting gives J equal to the excited
block minus E0 times the identity. Similarity preserves all four energies,
so the three eigenvalues are exactly the full-CI gaps in this complete sector.
The tests build both matrices from their actions and use SciPy `eig`
separately. Transposition preserves the spectrum, so the tests also require
the transposed action to fail the right-action pin.

All comparisons require finite values and zero relative tolerance.
The absolute limit is 1e−12 Ha for the ground residual, actions, step
agreement, adjoint identity and imaginary parts of roots. It is 1e−11 Ha
for sorted spectra and the Euclidean residual of each unit eigenvector.
