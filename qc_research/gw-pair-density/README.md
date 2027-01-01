# GW transition densities on a signed reciprocal mesh

This CPU research example evaluates dimensionless plane-wave matrix elements.
Run from the repository root with the scoped Python interpreter and NumPy 2.6.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/gw-pair-density "$py" -B - <<'PY'
import numpy as np
from pair_density import pair_density

rho = pair_density(
    [[-1, 1, 0]], [[1j]],           # bra support H and one band
    [[0, 0, 1]], [[1.0]],           # ket support K and one band
    [[1, -1, 1], [0, 0, 0]],        # requested G, in output order
    [5, 4, 3],
)
np.testing.assert_allclose(rho, [[[-1j, 0j]]], atol=1e-12, rtol=0)
print(rho[0, 0])
PY
```

## Interface and convention

`pair_density(h, bra, k, ket, g, mesh)` takes distinct integer triples in
each of the nonempty arrays `h[P,3]`, `k[Q,3]` and `g[R,3]`. The argument
`k` denotes **ket Miller indices**. Supply finite coefficient rows
`bra[I,P]` and `ket[A,Q]` for the initial and final bands. The output has
shape `[I,A,R]` and dtype `complex128`. Coefficients retain their given
normalization. Supply the ket in the unfolded basis at $k+q$.

For fractional position $s$, cell volume $\Omega$ and reciprocal-lattice
coordinates $k,q$, use

$$
\psi_{n,k}(s)=\Omega^{-1/2}e^{2\pi i k\cdot s}
\sum_H c_{n,k}(H)e^{2\pi i H\cdot s}.
$$

The Bloch factors cancel the momentum transfer, and the cell measure
$\Omega\,d^3s$ cancels the two normalization factors. Orthogonality selects
$K-H=G$, giving

$$
\rho_{ia}(G)=\langle\psi_{i,k}|e^{-2\pi i(q+G)\cdot s}|\psi_{a,k+q}\rangle
=\sum_H c_{i,k}(H)^* c_{a,k+q}(H+G).
$$

Missing coefficients are zero. The CPU path synthesizes periodic factors
once per band with unscaled inverse FFTs. Each bra multiplies the ket block
after conjugation of the bra. The forward transform averages over the mesh
and the requested bins are gathered before reusing the block. Both transforms
use `norm="forward"` on the last three axes. No extra phase or volume factor
is needed. For $M$ mesh points the FFT work is
$O((I+A+IA)M\log M)$ and grid storage is $O((I+A)M)$ plus $IAR$ outputs.

Each axis of positive integer length $N$ accepts labels from
$-\lfloor N/2\rfloor$ through $\lfloor(N-1)/2\rfloor$. The full interval
$[\min K-\max H,\max K-\min H]$ must also fit, even for a single requested bin.
Invalid supports or an aliasing mesh raise `ValueError`. Negative labels
index the corresponding natural FFT bins. For an even axis the Nyquist
label is negative. A reversed transition can require a larger mesh.

## Offline checks

```bash
bash qc_research/check.sh gw-pair-density
```

The independent [pin script](pin.py) sums scalar products under exact signed
difference keys in $O(PQ)$ work per pair. For NumPy inputs, `direct` converts
Miller indices to Python integers and coefficients to Python complex numbers
before arithmetic. This preserves negative differences for unsigned labels
and computes products of stored `complex64` values in double precision.
The script verifies the single-mode result analytically. For a second check
it explicitly evaluates $\sqrt{\Omega}\psi$
by complex exponentials and applies PySCF 2.15.1 `pyscf.pbc.tools.fftk` to
the full conjugated-left product with $e^{-2\pi i q\cdot s}$, dividing by
$M$. This follows the phase and pair ordering of
`pyscf/pbc/df/fft_ao2mo.py` (`get_mo_pairs_G`, inner `trans`) and the
unnormalized transform in `pyscf/pbc/tools/pbc.py` (`fftk`, `fft`).

Regenerate [the two JSON Lines records](pins.jsonl) offline with

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
d=qc_research/gw-pair-density
pins=$("$py" -B "$d/pin.py")
test -n "$pins"
printf '%s\n' "$pins" > "$d/pins.jsonl"
```

Only the direct sums supply expected values, encoded as real and imaginary
pairs. Tests require equal shapes, absolute error at most $10^{-12}$ and
zero relative tolerance. The negative control cancels conjugation of the
single amplitude $i$, changing $-i$ to $+i$. The same comparison must fail
with maximum error above one.

These synthetic states test the finite-basis identity at nonzero transfer.
The example assumes a common cell, omits Brillouin-zone folding, and computes
neither screening nor quasiparticle energies. The real Γ-point GW fixture
has no complex plane-wave coefficients for this check.
