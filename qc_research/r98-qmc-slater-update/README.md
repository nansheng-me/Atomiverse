# Signed Slater row updates

This offline CPU example follows three labeled particles of the same spin.
It checks each decision and inverse along a fixed path. It estimates neither
an energy nor a sampling uncertainty.

From the checkout root, use the research runner's Python environment.

```bash
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -B qc_research/r98-qmc-slater-update/pin.py
bash qc_research/check.sh r98-qmc-slater-update
PYTHONPATH=qc_research/r98-qmc-slater-update "$py" -B - <<'PY'
from slater import Slater
walker = Slater()
print(walker.move(0, 0.5, 1 / 128))
print(walker.coordinates, walker.determinant)
PY
```

The example moves particle 0 from −1 to 1/2 across particle 1 at zero.
The ratio is −1/8 and the acceptance probability is 1/64. The move succeeds,
leaving coordinates (0.5, 0, 1) and determinant −0.25. The return fields
are the signed ratio, acceptance flag and whether the proposal required
the dense fallback. Both `accepted` and `dense` are Python `bool` values,
so `json.dumps(move)` works even after recovery near a node.
Only accepted fallback moves solve for an inverse.
A proposal outside [−4, 4] returns a missing ratio and leaves the state intact.

## Update

For real occupied orbitals $1,x,x^2$, row $i$ of $A$ belongs to label
$i$. Never sort the labels. Store $D=\det A$ and $B=A^{-1}$ in float64.
The second column of $A$ holds the coordinates. A new row $v$ gives
$d=v-A_{i,:}$ and $A'=A+e_i d$. The determinant lemma gives

$$
r=D'/D=1+dB_{:,i}=vB_{:,i}.
$$

For the decision and reported ratio, evaluate the trial determinant as
$D'=\prod_{j<k}(x'_k-x'_j)$ and divide by the stored coordinate product
$D$. Only two factors change for these three particles. This avoids
cancellation in squared coordinates and keeps inverse drift out of the
strict comparison $u<\min(1,|r|^2)$. Equal coordinates give an exact
node, rejected even at $u=0$, with no inverse solve.

For an accepted move the Sherman–Morrison update uses the old inverse
and its own pivot $p=vB_{:,i}$, equal to $r$ in exact arithmetic,

$$
B'=B-B_{:,i}(dB)/p.
$$

For $n$ occupied orbitals the pivot costs $O(n)$ and the rank-one
correction costs $O(n^2)$. This example fixes $n=3$ and additionally
checks both full inverse products, an $O(n^3)$ check. Rebuild on the
same move if either infinity-norm residual exceeds $10^{-11}$ or the
candidate inverse is nonfinite. Go directly to a rebuild on acceptance
for nonfinite $p$, $|p|\le10^{-8}$ or an accumulated roundoff estimate
above $10^{-12}$.

The rebuild solves against the identity with SciPy 1.18.1
`scipy/linalg/_decomp_lu.py` (`lu_factor`, `lu_solve`). Check both
products again, using the $10^{-6}$ stress limit for near-node solves
with minimum particle separation at most $10^{-8}$. Singular factors,
nonfinite entries or excessive residuals raise `numpy.linalg.LinAlgError`
and leave the walker unchanged. For example, at $(1+t,1-t,1)$ with
$t=2^{-28}$ the coordinate determinant is nonzero, but rounding makes
the third matrix column exactly twice the second minus the first.

The initial inverse is exact. After each accepted move, add
$n\epsilon\|A\|_\infty\|B\|_\infty$ to the estimate, using float64
machine epsilon and the new matrices. A fresh solve discards earlier
terms but contributes its own term. The estimate combines the rounding
scale for a length-$n$ dot product with the current condition number.
It costs $O(n^2)$ and is a heuristic for deciding when to rebuild.
A cluster near a wall can require consecutive solves. Rejections leave
the estimate unchanged.

## Independent checks

The pin prints one JSON object with versions, seed, inputs, determinants,
ratios, decisions, trial inverses and two-sided residuals. For coordinates
$(a,b,c)$ it expands each dense determinant along the first row as
$bc^2-cb^2-a(c^2-b^2)+a^2(c-b)$ with Python `Fraction` arithmetic,
rounding only the final determinant to float64. It checks each decision
against the Vandermonde product. The trial inverse uses NumPy 2.6.0
`vander(increasing=True)` and `solve` in `numpy/linalg/_linalg.py`.
Using an inverse row instead of a column in the example gives 0.5 and
must fail the ratio check.

The grid spans [−4, 4] in steps of 1/8. Starting at (−1, 0, 1),
`default_rng(98)` draws a displacement from [−0.125, 0.125] and then a
uniform for particle `k % 3`. The independently advanced chains agree on
61 acceptances and 3 rejections in 64 steps, ending at (−2.625, −0.25, 1)
with analytic determinant 10.76171875.

The pin's `clustered` path takes 86 leftward steps and two rightward
steps at zero uniform. It ends at (−3.75, −3.5, −3.25). Both inverse
products are checked after every move, including the two final solves.
A separate path to $(3.125,0,3)$ checks rejection just above $(7/75)^2$.
The move completing $(-3.5,-3.625,-3.75)$ requires an immediate rebuild.
Another regression repeats 40 round trips of five grid steps left and
five right for each particle, checking the original determinant and
inverse after each return.

The separate off-grid stress case moves particle 0 to $2^{-28}$ with
uniforms 0 and 0.5 to exercise both outcomes. Returning from the accepted
state also requires a rebuild. Additional checks cover a grid tie at
$u=(105/128)^2$, a rejection near $-1$ with ratio $(-1+2^{-28})2^{-29}$,
and recovery from $2^{-23}$ to $-0.875$. Signed ratios and determinants use relative
tolerance $10^{-12}$ and absolute tolerance $10^{-14}$, with zero absolute
tolerance for the tiny nonzero values and exact zero at a node. The relative
infinity-norm inverse error and both residual norms
$\|AB-I\|_\infty,\|BA-I\|_\infty$ must each be at most $10^{-11}$
on regular states and $10^{-6}$ at the stress point.
