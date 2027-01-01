# Honeycomb magnon density of states

This CPU research example treats a periodic, isotropic nearest-neighbor
Heisenberg ferromagnet, $H=-J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j$
with $J>0$ and identical spins $S$. Energies above the polarized ground state
are expressed as $x=\hbar\omega/(JS)$. The model describes one magnon.
It omits anisotropy, external fields and magnon interactions.

## Run locally

From the checkout root, use the same Python environment as the scoped runner
with NumPy and SciPy installed. The example prints the two integrated branch
weights and the total mode count. The pin prints one JSON object.

```bash
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -B - <<'PY'
import sys
sys.path.insert(0, "qc_research/r98-spec-magnon-dos")
import numpy as np
from magnon_dos import branches, dos

edges, counts, density = dos(branches(192))
print(density @ np.diff(edges), counts.sum())  # [0.5 0.5] 73728
PY
"$py" -B qc_research/r98-spec-magnon-dos/pin.py
bash qc_research/check.sh r98-spec-magnon-dos
```

## Mesh and normalization

Each A site in cell $(i,j)$ couples to B in $(i,j)$, $(i+1,j)$ and $(i,j+1)$.
The single-spin-flip Hamiltonian in these units is the graph Laplacian.
Fourier transformation gives diagonal entries 3 and off-diagonal entries
$-f$ and $-f^*$, where $f=1+e^{iu}+e^{iv}$. Thus $(3-x)^2=|f|^2$.

`branches(N)` returns $3-|f|$ and $3+|f|$ as a real array of shape
`(2, N, N)`. Both phases independently sample $2\pi j/N$ for
$j=0,\ldots,N-1$. Broadcasting a single phase vector costs $O(N^2)$ time
and space including the returned energies. Any spectrum with this layout
can use the same `dos` function. It checks finite real energies and support
before clipping endpoint roundoff up to $10^{-12}$. It promotes lower-precision
energies to at least float64 during clipping so the histogram edges retain
double precision even for float32 input.

The 32 edges delimit 31 equal bins on $[0,6]$. Interior edges belong to the
bin on the right, and the last bin includes 6. NumPy's `histogram` counts
each branch separately. Both counts and densities have shape `(2, 31)`.
The density in bin $i$ is its count divided by $2N^2(x_{i+1}-x_i)$.
Use the returned edge differences for integration, since the represented
widths can differ slightly from $6/31$.
Each branch contributes exactly $N^2$ modes. Integrated weights must be
0.5 per branch and 1 in total within $10^{-12}$. Sum the density rows for
the total DOS per unit $x$.

## Independent checks

- **Finite torus.** In `pin.py`, `dense_spectrum` adds a block with diagonal
  1 and off-diagonal −1 per bond of a 6 × 6 torus. NumPy's `linalg.eigvalsh`
  diagonalizes the real 72 × 72 matrix. All sorted energies agree within
  $10^{-12}$ (observed maximum $4.45\times10^{-15}$ or less). Direct edge
  comparisons give identical integer counts. At Γ, K and M the energy pairs
  are (0, 6), (3, 3) and (2, 4) within $10^{-12}$.
- **Moments.** The normalized traces of adjacency powers through order four
  are 1, 0, 3, 0, 15. Bipartiteness forbids odd returns. With no four-cycles,
  four steps allow nine returns via the origin at step two and six retraced
  two-bond paths. Expanding $(3I-A)^p$ gives raw moments 1, 3, 12, 54, 258.
  The fourth moment about 3 is 15. Tests use unbinned energies and absolute
  tolerance $10^{-11}$. Replacing $f$ by $\sqrt{3/2}(1+e^{iu})$ preserves
  orders zero through three but gives 13.5 for the fourth moment about 3.
- **Continuum.** In `radial_cdf`, the first two unit phasors have resultant
  $s=2\cos t$ with $t$ uniform on $[0,\pi/2]$. The third has uniform relative
  angle. The fraction of angles giving length at most $r$, averaged over
  $t$, yields

$$
F(r)=\frac{2}{\pi^2}\int_0^{\pi/2}
\arccos\!\left(\operatorname{clip}\left(
\frac{s^2+1-r^2}{2s},-1,1\right)\right)\,dt .
$$

At $s=0$ the length is 1. We set $F(0)=0$ and $F(3)=1$.
SciPy's `integrate.quad` splits at interior values $s=|1-r|,1+r$,
with absolute and relative tolerances $10^{-12}$ and required estimated
error below $2\times10^{-12}$ per integral. Differencing
$[1+\operatorname{sign}(x-3)F(|x-3|)]/2$ at the edges gives continuum
bin masses. Reflection about 3 supplies the upper half of the CDF.

For $N=24,48,96,192$, the sums of absolute bin-mass errors were
0.1095684, 0.0600083, 0.0210126 and 0.0062861. The regression requires
strict decreases on these meshes and a final error below 0.01. Other
mesh sequences need not converge monotonically.
