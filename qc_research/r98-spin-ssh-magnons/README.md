# One magnon on an open dimerized chain

This CPU research example checks how the two ends of an SSH pattern of
alternating exchange strengths affect a single spin flip. It assumes spin
1/2, isotropic nearest-neighbor exchange, zero field and $\hbar=1$. Supply
one finite positive real $J_i$ per bond from left to right as integers or
floating-point values in common energy units. Each must convert to a finite
positive float64. Large Python integers such as `2**65` work even when NumPy
stores them in an object array. `magnons` checks the element types before
conversion and raises `ValueError` for complex or nonfinite inputs.
There is no closing bond.
The calculation covers the one-flip sector only and makes no claim about
bulk topology or a device backend.

## Run from the checkout root

With the local research environment available, run the tests, regenerate
the JSON pins and print the weak-ended six-site spectrum.

```bash
bash qc_research/check.sh r98-spin-ssh-magnons
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=qc_research/r98-spin-ssh-magnons
"$py" -B "$d/pin.py"
PYTHONPATH="$d" "$py" -B - <<'PY'
from test_magnons import magnons
ground, diagonal, off_diagonal, energies = magnons((0.5, 1.5, 0.5, 1.5, 0.5))
print(ground, diagonal, off_diagonal, energies)
PY
```

## Why the endpoints matter

For $H=-\sum_i J_i\,\mathbf S_i\cdot\mathbf S_{i+1}$ the all-up energy is
$E_F=-\sum_i J_i/4$. A flip at site $i$ changes each incident bond from
parallel to antiparallel, raising its longitudinal energy by $J/2$.
The transverse terms move the flip across that bond with amplitude $-J/2$.
In the site basis the excitation operator is therefore

$$
K=\sum_i \frac{J_i}{2}
(|i\rangle-|i+1\rangle)(\langle i|-\langle i+1|).
$$

Each end receives only one half-bond. The uniform vector has zero energy
because all row sums vanish. Positive bonds force any zero mode to have
equal amplitudes on adjacent sites, so there is exactly one.

`magnons(bonds)` returns $E_F$, the diagonal and first off-diagonal of $K$,
and all excitation energies in ascending order relative to $E_F$.
It uses `math.fsum` to accumulate the exchanges before dividing by four,
preserving tiny contributions. If the sum overflows, it uses `math.fsum`
on the quarter-bonds instead.
The four bonds `(4e307, 6e307, 4e307, 6e307)` give $E_F=-5\times10^{307}$
in agreement with the full spin projection.

For the eigensolve, write $\max_i J_i = m 2^e$ with $1/2 \le m < 1$.
The solver receives $2^{-e}K$ and its eigenvalues are multiplied by $2^e$.
Small exchanges are scaled up before halving. For large exchanges only
the solver inputs are scaled down. The returned matrix entries are in
the original units and round to float64. For example, at the smallest
positive float64, $J/2$ rounds to zero but the dimer energies remain
$0$ and $J$. Results must fit in float64, and a single scale cannot
resolve arbitrarily large ratios between bonds.

The two diagonal slices accumulate the contributions in linear time. SciPy 1.18.1
(`scipy/linalg/_decomp.py`, `eigvalsh_tridiagonal` with LAPACK `sterf`)
computes all eigenvalues in $O(N^2)$ time with $O(N)$ storage for $N$ sites.

## Excitations near overflow

A scaled eigenvalue can round up in the solver and overflow when multiplied
by $2^e$. For example, with bonds `(1.3482698511467367e308, 1.0272532199213233e308)`,
the three-site upper level $(a+b+\sqrt{a^2-ab+b^2})/2$ rounds to
`1.7976931348623157e308`. Increasing the second bond by one float64 step
makes this level overflow. Genuine overflow follows NumPy's error policy.

The row norm bounds the energies by $2\max_i J_i$. When this bound can
approach overflow, `magnons` refines levels within $\sqrt{\epsilon}$ of the
scaled float64 maximum, where $\epsilon$ is machine epsilon. It bisects the
integer multiples of the largest float64 spacing $u=2^{971}$. At a midpoint
$x=(k+1/2)u$, the Sturm count gives the number of levels below $x$.
For the leading minors of $K-xI$, start with $p_{-1}=0$, $p_0=1$ and use

$$
p_i = ((J_{i-1}+J_i)/2-x)p_{i-1}-(J_{i-1}/2)^2p_{i-2},
\qquad J_0=J_N=0.
$$

Count sign changes starting at $p_0$, ignoring zeros. If $p_N=0$, include
the tied level for even $k$ to round to nearest even. Multiplying the shifted
matrix by twice the common denominator of the original binary bonds keeps
the signs exact with integer arithmetic. Each refined level needs at most
54 passes of $O(N)$ arithmetic operations. The integers grow with chain
length, so this check is intended for small chains.

## Independent check

[The pin script](pin.py) constructs the real two-spin operator
$B=S_z\otimes S_z+(S^+\otimes S^-+S^-\otimes S^+)/2$ once.
`finite_spin_block` embeds each $-J_i B$ between identities on the remaining
sites using NumPy 2.6.0 `kron` (`numpy/lib/_shape_base_impl.py`). It reads
$E_F=H_{00}$ directly. With site zero leftmost, a single down spin has
basis index $2^{N-1-i}$. Total $S_z$ conservation implies exactly zero
coupling to the complement, which the script checks before selecting all
pairs of these indices with `ix_` (`numpy/lib/_index_tricks_impl.py`).
It subtracts $E_F I$ and calls `eigvalsh` (`numpy/linalg/_linalg.py`).
Full construction costs $O(N4^N)$ time and $O(4^N)$ memory, so use this
oracle only for small chains.

[The tests](test_magnons.py) compare the full site-ordered block to the
projection and both spectra and reference energies to the saved pins.
They check finite float64 results, zero row sums and one zero mode with
absolute tolerance $10^{-12}$ in exchange units and zero relative tolerance.

- The unit dimer has excitation energies 0 and 1.
- Six sites with alternating 0.5 and 1.5 bonds give $E_F=-1.125$ and end
  diagonals 0.25 for weak ends. Strong ends give $E_F=-1.375$ and end
  diagonals 0.75. The level at 0.5 moves to 1.5.
- Five sites starting with 0.5 have unequal end diagonals 0.25 and 0.75,
  so the block comparison detects reversed site order.
- As a negative control, replacing only the two weak-end diagonals by the
  bulk value 1 leaves a row sum of 0.75 at each end. The lowest energy
  rises to about 0.0853533, above the required 0.05 threshold, and the
  spectrum disagrees with the pin.
