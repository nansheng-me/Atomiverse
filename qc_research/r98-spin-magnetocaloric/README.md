# Magnetocaloric response of a spin-½ triangle

This offline CPU example gives **totals per equilateral triangle** for three
spin-½ sites with isotropic antiferromagnetic exchange. Each of the three
bonds occurs once in

$$
H = J\sum_{i<j}\mathbf S_i\cdot\mathbf S_j - h\sum_i S_i^z,
\qquad J=k_B=g\mu_B=1.
$$

Use the research environment from the worktree root.

```bash
d=qc_research/r98-spin-magnetocaloric
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH="$d" "$py" -B - <<'PY'
from triangle import thermodynamics
M, C_h, S = thermodynamics([1.49, 1.50, 1.51], 0.02)
print(M, C_h, S)
PY
"$py" -B "$d/pin.py"
bash qc_research/check.sh r98-spin-magnetocaloric
```

`thermodynamics(h, temperature)` accepts finite real fields and strictly
positive finite temperatures. Scalars or arrays follow NumPy broadcasting.
A complex value in either argument raises a `ValueError` naming the argument,
even when the value is inside an object array or its imaginary part is zero.
The function returns magnetization $M=\langle S^z_{\rm tot}\rangle$, heat capacity at
fixed field $C_h$ and entropy $S$ in that order, with natural logarithms.
For a grid, give the fields a column axis and pass a vector of temperatures.

## CPU calculation

The three bits of a basis state label up spins. A state with $n$ up spins
has $m=n-3/2$. Exchange preserves $m$. Each parallel bond contributes
$1/4$ to the diagonal. Each antiparallel bond contributes $-1/4$ there and
$1/2$ to the state with both bits flipped. At import, NumPy
`linalg.eigvalsh` diagonalizes the four real symmetric blocks of dimensions
1, 3, 3, 1, keeping all eight eigenvalues and their projections.

In each block of dimension $d$, all diagonal entries equal $a$ and all
off-diagonal entries equal $b$. The uniform vector has eigenvalue
$a+(d-1)b$ and the orthogonal subspace has $a-b$. Both are multiples of
$1/4$. The code checks the computed levels against that grid within 16
float64 machine epsilons and removes roundoff to preserve degeneracy at
very low temperature. Tests also check the unrounded spectrum.

For $E_i=E_i^0-hm_i$, define $x_i=(E_i-\min E)/T$,
$Z'=\sum_i e^{-x_i}$ and $p_i=e^{-x_i}/Z'$. The calculation first takes
energy and projection differences from a field-aligned exchange ground
state to retain small gaps. A common energy offset cancels in $p_i$.
With $\bar x=\sum_i p_i x_i$ the three reductions are

$$
M=\sum_i p_i m_i,\qquad C_h=\sum_i p_i(x_i-\bar x)^2,
\qquad S=\ln Z'+\bar x.
$$

The full field-dependent energy enters the variance. Diagonalization costs
$O(\sum_d d^3)$ once over the blocks. For $N$ field-temperature pairs the
broadcast reductions take $O(8N)$ work and storage.

## Independent checks and limits

The standalone `pin.py` uses $2\sum_{i<j}\mathbf S_i\cdot\mathbf S_j =
\mathbf S_{\rm tot}^2-9/4$. Adding the spins gives two spin-½ doublets
at $-3/4$ and one spin-3/2 quartet at $+3/4$. The pin enumerates every
projection in every copy using 60-digit Decimal arithmetic. It computes
$C_h=\sum_{i<j}p_i p_j[(E_i-E_j)/T]^2$ over pairs of states and
$S=-\sum_i p_i\ln p_i$. Each JSON line contains `h`, `T`, `M`, `C_h` and `S`.

The two lowest $m=1/2$ levels meet $m=3/2$ at $h=3/2$. As $T\to0^+$,
the ground states have equal probability and $C_h\to0$.

| Field | M | S |
| --- | --- | --- |
| 0 | 0 | ln 4 |
| 0 < h < 1.5 | 1/2 | ln 2 |
| 1.5 | 5/6 | ln 3 |
| h > 1.5 | 3/2 | 0 |

Reversing the field reverses only $M$. Removing one doublet in the negative
control changes the crossing to $M=1$ and $S=\ln 2$ at $T=0.001$ within
the test tolerance. The same comparison must reject this corrupted result.

Tests require finite results and absolute error at most $10^{-12}$ with
zero relative tolerance for all three observables at 75 points. The fields
are 0 and both signs of 0.5, 1.4, 1.49, 1.5, 1.51, 1.6 and 2. The temperatures
are 0.001, 0.02, 0.25, 1 and 5. Exchange levels and the crossing field
use $10^{-13}$ absolute tolerance.

Exact enumeration eliminates sampling uncertainty. Float64 rounding and
underflow of negligible populations limit numerical precision. Thermal
occupation of excited states gives physical corrections to the limiting
values. Equal bonds and an isolated triangle are model assumptions that
exclude distortions and interactions between triangles.
