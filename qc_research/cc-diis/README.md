# Coupled-cluster DIIS fallback

This CPU research model tests which CC amplitude survives a singular Pulay
solve. It takes explicit, dimensionless, flattened singles and doubles
`T_new = [t1_new, t2_new]` and the Jacobi increment `e = T_new - T_old = R/D`.
It models one mixing step. It does not run a CC energy calculation, exercise
the native C++ implementation or establish a device result.

Run from the worktree root in Bash with the offline Python 3.12 environment
selected by the research runner.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/cc-diis "$py" -B - <<'PY'
from diis import CcAmplitudeDiis
mixer = CcAmplitudeDiis(max_vectors=3)
mixer.step([1, 0, 0], [1, 0, 0])
mixer.step([0, 1, 0], [0, 2, 0])
print(mixer.step([0, 0, 1], [1, 0, 0]), mixer.size)  # [0.  0.2 0.8] 2
PY
"$py" -B qc_research/cc-diis/pin.py
bash qc_research/check.sh cc-diis
```

The default depth is eight. Each call snapshots two finite real vectors of
the same fixed length before returning a separate float64 array. Invalid
shapes and nonfinite input raise `ValueError` before insertion. The read-only
`size` counts retained pairs. Use a fresh mixer for each stream.

## Why the oldest pair goes

With errors and amplitudes in the rows of E and T, Pulay mixing minimizes
‖Eᵀc‖² subject to 1ᵀc = 1 and returns cᵀT. Let b be the newest
error. Form D with columns b − eᵢ for all earlier errors. Eliminating the
newest weight gives

```text
minimize ‖b − D x‖²,    c = (x, 1 − sum(x)).
```

The weights are unique exactly when D has full column rank. A duplicate
error or an error at the midpoint of two others gives an affine dependence.
Two distinct proportional errors still give one nonzero column and a unique
mixture. A singular bordered solve can return finite, invalid coefficients,
so each attempt uses the rank returned by NumPy's SVD least-squares solver
(`lstsq` with `rcond=None`). The cutoff is the largest singular value times
float64 machine precision times the larger dimension of D. Near that cutoff
retention can depend on rounding.

On each attempt, a zero row of D means that error component is constant
across the remaining pairs. Its squared value adds a constant to the
objective. Setting the corresponding entry of the right-hand side to zero
keeps it from obscuring small variations in other components. D keeps its
original dimensions for the rank cutoff.

An offset orthogonal to all columns of D can span several varying
rows. It leaves the exact weights unchanged, but roundoff in the
least-squares projection can mix a large offset into small differences.
A perturbation δb can change the weights by up to ‖δb‖ / σ_min(D).
Nearly parallel columns also amplify errors in D. For a relative
perturbation of size ε in D, the first-order change in the weights
can be of order ε κ(D) ‖b‖ / σ_min(D), where κ = σ_max / σ_min.
After checking rank and finiteness, the mixer keeps the SVD solution
when the masked target satisfies ‖b‖ ≤ σ_min / κ. It scales both
sides by the same power of two to put the largest absolute entry of D
in [1/2, 1). This estimates sensitivity without guaranteeing an error bound.
For larger targets the mixer uses exact projection and mixing.

The projection converts the stored residuals of the surviving pairs to
integers times a common power of two **before** subtracting them. It then
forms the columns b − eᵢ in integer arithmetic. Subtracting first in
float64 can make a difference appear to have a component along an
orthogonal offset. Even an exact solve using those rounded columns can
give incorrect weights. The common scale cancels in DᵀD x = Dᵀb.
Integer dot products and rational elimination preserve the projection.
The mixer computes the newest weight as 1 − sum(x), converts the stored
amplitudes to exact fractions and rounds only the final components of cᵀT
to float64. Rounding large opposing weights separately can lose their sum.
Full column rank makes DᵀD positive definite, so no pivoting is needed.
This takes O(nm² + m³) arithmetic operations at depth m. Large integers
and fractions can cost substantially more than floating-point operations.
The projection cannot recover differences lost in the input or change
the SVD rank cutoff.

The floating-point path evaluates T_new + Σᵢ xᵢ(Tᵢ − T_new).
Both paths preserve identical amplitudes exactly.

At capacity the new pair replaces the oldest. On rank loss, solver failure
or nonfinite differences, coefficients or output, the mixer evicts the
oldest pair and retries on the remaining columns. A singleton returns its
amplitude exactly. For vector length n and depth m, storage is O(mn).
A full-rank step costs O(nm²) for the solve and O(nm) for mixing.
Successive retries can bring the total to O(nm³).

The contract follows [CC packing and mixing](../../src/cpu/scf/ccsd_spatial.cpp),
[CcAmplitudeDiis::step](../../src/cpu/scf/internal/cc_diis.cpp) and
[pulay_coefficients](../../include/atomiverse/cpu/linalg/pulay.h).
See Pulay, *Chem. Phys. Lett.* **73**, 393 (1980), and Scuseria, Lee and
Schaefer, *Chem. Phys. Lett.* **130**, 236 (1986).

## Independent check

[The pin script](pin.py) specifies each surviving suffix by inspection.
For two distinct errors a and b, minimizing ‖b + t(a − b)‖² gives
t = b·(b − a)/‖a − b‖² and weights (t, 1 − t). It evaluates these with
integer dot products and `fractions.Fraction`. Coordinate basis amplitudes
reveal the original slot weights, including zeros for all discarded pairs.

For u = (1, 0, 0) and v = (0, 2, 0), the key prefixes are

| Errors | Retained indices (zero-based) | Mixed vector |
| --- | --- | --- |
| u, u | 1 | (0, 1, 0) |
| u, u, v | 1, 2 | (0, 4/5, 1/5) |
| u, v, u | 1, 2 | (0, 1/5, 4/5) |
| u, v, v | 2 | (0, 0, 1) |
| u, 2u | 0, 1 | (2, −1, 0) |

PySCF 2.15.1 normally packs symmetry-reduced doubles in
`pyscf/cc/ccsd.py` (`amplitudes_to_vector`, `CCSDBase.run_diis`) and infers
successive differences. In `pyscf/lib/diis.py`, `DIIS.extrapolate` projects
onto modes with |eigenvalue| > 1e−14 when any magnitude is below 1e−14.
This can retain duplicate errors. Each pin therefore runs a fresh
`DIIS(incore=True).update(T, xerr=e)` sequence on the prescribed suffix
only. The JSON Lines output includes inputs, retained indices, rational
weights, both amplitudes, versions and tolerances.

[The tests](test_cc_diis.py) require exact counts and singleton values,
finite outputs, unit weight sum and componentwise agreement to 1e−12
absolute with zero relative tolerance and no matching NaNs. They also
check duplicate errors (7/8, 7/8) and the collinear sequence (9/8, 7/8,
11/8) along one axis. After evicting the midpoint, the last two weights
11/4 and −7/4 cancel the residual exactly. The tolerance applies to the
small, well-scaled pins.

Further checks exercise cancellation. Seven identical components of
1 or 0.1 must remain unchanged for proportional errors separated by
2⁻⁵³ or 2⁻³⁰ in each component. For errors (1, 0, 0), (1, −t, 0), (1, t, 0),
evicting the midpoint leaves the objective 1 + t²(1 − 2x)². The weights
must be equal within 1e−12 for t = 1e−10 and t = 2⁻⁵⁴, including when
the first two coordinates are swapped.

For errors (1 + y, 1 − y, 0) with y = 0, −t, t, both varying coordinates
contain the offset. After midpoint eviction the squared norm is
2 + 2t²(1 − 2x)². Both coordinate orders must retain two pairs and give
(0, 1/2, 1/2) within 1e−12 for t = 2⁻²⁰, 2⁻³² and 2⁻⁵².

The three-pair check adds t times each permutation of (2, −1, −1, 0)
among the first three coordinates to (1, 1, 1, 0), with the last error
also inserted first. After duplicate eviction, the deviations are
orthogonal to the offset and sum to zero. Only equal weights cancel them.
The expected result is (0, 1/3, 1/3, 1/3) within 1e−12 for the same
three values of t.

The unequal-scale check uses v = s(1, −1, 0, 0) and w = t(1, 1, −2, 0)
with (s, t) = (2⁻³², 2⁻⁵²) and (2, 2⁻³² + 2⁻⁵¹). It inserts
−av, v + w, v − w, −av, both with and without the common offset
(1, 1, 1, 0). In the second case with a = 2, the stored residuals
are exact but float64 subtraction gives dot products of ±2⁻⁵⁰ with
the offset instead of zero. After eviction, cancelling w requires
equal weights on the middle two entries. Cancelling v and enforcing
unit sum then gives (0, a, a, 2) / (2a + 2). The test requires three
retained pairs and agreement within 1e−12 for a = 2 and a = 1.

Two more checks repeat the first error after each permutation of three
pairs. All six orders must retain three pairs and agree within 1e−12.

- For a = (−2t, 1 − t), c = (−2t, 1 + t), b = (t, 1) and t = 2⁻⁵²,
  zero residual requires w_a + w_c = 1/3 and w_a − w_c = 1/t.
  Giving a and c the same basis amplitude exposes their sum. The other
  amplitude has weight 2/3.
- For e₀ = (1, 1), e₁ = (−1 − s, −1 + s), e₂ = (s/2, −s/2) and s = 2⁻⁴⁴,
  the columns of D are nearly parallel when e₂ anchors the solve.
  The identity e₀ + e₁ + 2e₂ = 0 fixes the weights at (1/4, 1/4, 1/2).

To replay the negative control in the same shell, run this command.
It must exit with an assertion failure because dropping the newest pair
gives (4/5, 1/5, 0) for u, v, u.

```bash
PYTHONPATH=qc_research/cc-diis "$py" -B -c 'from test_cc_diis import drop_newest_control; drop_newest_control()'
```
