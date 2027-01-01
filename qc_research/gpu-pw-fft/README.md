# Complex plane-wave FFT on CPU

This research example simulates the full complex scatter, synthesis and
projection for an untranslated periodic grid. It covers the local-potential
term alone. It excludes kinetic energy, real-only packing, symmetry reduction,
Bloch phases and device execution.

## Run from the worktree root

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/gpu-pw-fft/pin.py
bash qc_research/check.sh gpu-pw-fft
PYTHONPATH=qc_research/gpu-pw-fft "$py" -B - <<'PY'
import numpy as np
from pw_fft import WaveFFT

plan = WaveFFT((4, 6, 8), [(-1, 2, -3), (0, 0, 0)])
c = np.array([[1j, 0.5]])
assert plan.scatter(c)[0, 131] == 1j
u = plan.synthesize(c)
np.testing.assert_allclose(plan.project(u), c, atol=1e-12, rtol=0)
PY
```

## Layout and scale

Give `WaveFFT` three positive integer dimensions and an ordered array of
$M$ integer triplets. For $B$ bands and $N=n_x n_y n_z$ points, coefficients
have shape $(B,M)$ and full grids have shape $(B,N)$, including for one band.
All outputs are complex128. `scatter` fills the unoccupied slots with zeros.
The cached slot for $G=(h,k,l)$ is

$$
s(G)=(h\bmod n_x)+n_x((k\bmod n_y)+n_y(l\bmod n_z)).
$$

Triplets may mix Python and NumPy integers. Each component wraps before
conversion to a grid index, even if it exceeds the signed index range.
Floating-point components and wrapped duplicates raise `ValueError`.
The same x-fastest order applies to
$r=(x,y,z)$ in real space. For each band, `synthesize` returns $u=Ec$ and
`project` returns $a=E^\dagger f/N$ in the original mode order, where

$$
E_{rG}=\exp[2\pi i(hx/n_x+ky/n_y+lz/n_z)].
$$

The finite geometric sums for distinct slots give $E^\dagger E=NI$, so
projection recovers $c$ and the grid mean of $|u|^2$ equals $\sum_G |c_G|^2$.

SciPy transforms only the last three axes of a $(B,n_z,n_y,n_x)$ view.
The inverse uses `norm="forward"` for unscaled synthesis. After the forward
transform only the gathered coefficients are divided by $N$. Each direction
costs $O(BN\log N+BM)$ work with $O(BN+M)$ storage including the slot map.

## Independent regression

`pin.py` uses scalar complex exponentials of the original signed frequencies
and direct sums, with $O(BNM)$ work and $O(NM+BN)$ storage. It emits one JSON
record with inputs, hand-calculated slots and reference results. Complex values
are pairs of real and imaginary parts. The 4 × 6 × 8 case has two independent
bands and six modes including DC, negative and Nyquist frequencies. A separate
complex impulse at $(1,2,3)$ checks projection. The weighted case projects
$V u$ with $V=1+0.5\cos(2\pi x/n_x)$, which mixes DC with $(1,0,0)$.

The suite checks every scatter slot exactly and uses absolute tolerance
$10^{-12}$ with zero relative tolerance for the bounded numerical cases.
Both the z-fastest layout and the unscaled gather must fail their respective
comparisons with maximum absolute errors above $10^{-6}$.

For a secondary comparison, PySCF 2.15.1 provides `ifft` and `fft` in
`pyscf/pbc/tools/pbc.py`. With `mesh = (nz, ny, nx)`, the equivalent results
are `N * ifft(grid, mesh)` and `fft(f, mesh)[:, slots] / N`. These functions
can share the SciPy transform, so the scalar sums supply the independent pin.
