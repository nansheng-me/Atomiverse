# Ambiguous diagonal GW roots

This CPU research example returns every peak with physical spectral weight
for **one orbital** of a finite, real, undamped self-energy. A split spectrum
can satisfy every moment sum rule and still have no unique quasiparticle.

Run from the checkout root with the Python environment of the scoped runner.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/gw-roots "$py" -B - <<'PY'
from roots import Dyson

model = Dyson(0, [-1, 1], [0.75, 0.75])
s = model.solve()
print(s.peaks, s.moments)
print(s.strongest, s.runner_up, s.gap, s.reasons, s.selected)
assert s.ambiguous and s.reasons == ("no_majority",) and s.selected is None
PY
```

The central peak has weight 0.4. Each satellite has weight 0.3. The
0.1 lead alone would miss the lack of a majority.

## Inputs and decision

Pass a scalar static energy \(h=\epsilon_p-\sum_{i\,\mathrm{occ}}(pi|ip)-v_{xc,p}\)
in Ha and matching arrays of real pole energies \(E\) in Ha and nonnegative
residues \(w\) in Ha². All entries must be finite. The arrays may have the
orbital-by-mode shape returned by the [Γ fixture](../fixtures/gw/gw.py).
The [regression](test_roots.py) calls `modes` once, then streams orbitals
through `poles` and checks each peak with `correlation`. The derivative is
evaluated at the Dyson energy, which generally differs from the starting
orbital energy used for a linearized update.

`Dyson.assess(energies, weights)` accepts an independent backend's projected
spectrum in increasing energy order. Omitting weights derives them from
the derivative at the supplied energies. Assessment checks interlacing,
residuals and moments, then compares the weights with the reciprocal
derivatives at both the supplied energies and independently refined roots.
A displacement near a pole can change the weight substantially even when
its energy residual is tiny. Assessment keeps the original peaks and rejects
invalid data, including complex entries in object arrays, with `ValueError`.
The returned `Spectrum` includes the peaks, raw moments, strongest and
runner-up peaks, their absolute weight gap, and every applicable reason.

- `no_majority` means the strongest weight is at most 0.50.
- `small_lead` means the gap is at most 0.05.

These are research choices. A majority assigns more weight to one state
than to all satellites together. The five percentage point margin flags
near ties even with a narrow majority. Both comparisons allow an absolute
slack of 1e-10. Either flag makes `ambiguous` true and `selected` absent
(`None`). Exact weight ties are listed in increasing energy order. With no
active poles the sole peak is \((h,1)\) and the runner-up is `Peak(None, 0)`.

## Calculation and checks

Discard zero residues and sum residues only at exactly identical energies.
This removes decoupled auxiliary directions. With \(r\) distinct active poles,
the arrowhead matrix \(A\) has diagonal \((h,E)\) and couplings
\(A_{0i}=A_{i0}=\sqrt{w_i}\) for \(i=1,\ldots,r\). The Schur complement gives

\[
[(zI-A)^{-1}]_{00}=1/F(z),\qquad
F(z)=z-h-\sum_i\frac{w_i}{z-E_i},\qquad
Z_j=\frac{1}{F'(x_j)}=\left(1+\sum_i\frac{w_i}{(x_j-E_i)^2}\right)^{-1}.
\]

Since \(F'>0\), each interval between poles and each exterior interval
contains one zero. The off-diagonal block has norm \(\sqrt{\sum_i w_i}\).
Expand the diagonal range by this amount at each end.
Multiply \(F\) by the distance to the nearest adjacent pole. Its finite
limit is **−w at a left endpoint and +w at a right endpoint**. This keeps
the sign and avoids evaluating a singularity.

Solve for the offset \(t=x-E_*\) from the pole nearest the root. Each tail
has one adjacent pole. Between two poles, a nonnegative midpoint value of
\(F\) puts the root in the left half, otherwise it lies in the right half.
Shift the poles and \(h\) by \(E_*\). Form each exterior bound in these
coordinates, round it outward and check the sign. If rounding in the pole
sum still puts it inside the root, double the exterior distance. SciPy
`brentq` checks the bracket. Its tolerance of four float64 epsilons scales with
the pole distance. For example, at \(h=E=1\) Ha and \(w=2^{-42}\) Ha²,
the roots are \(1\pm2^{-21}\) Ha with weights of exactly one half. Stopping
on the absolute energy scale can shift a root by one floating-point step
and change a weight by more than 1e-10.

The absolute tolerance is the smallest positive float64 in Ha. Failure to
converge within 150 iterations raises `RuntimeError`. Compute the derivative
using \(t-(E_i-E_*)\) before restoring the original energy for interlacing,
residual and moment checks. At \(h=E=1\) Ha and \(w=2^{-105}\) Ha², the
restored energies are one float64 step on either side of 1. Those steps
have different sizes, so subtracting 1 again would give weights of 1/3
and 2/3. The refined offsets give 1/2 each. In this case `assess` rejects
the rounded energies because no weights can satisfy both derivative checks.

Projection onto orbital zero gives \(M_k=\sum_j Z_j x_j^k=(A^k)_{00}\).
Require \(M_0=1\), \(M_1=h\), \(M_2=h^2+\sum_i w_i\) within absolute
1e-10 in 1, Ha and Ha² respectively, without renormalization. Require all
\(r+1\) interlacing roots, positive weights, residuals at most 1e-9 Ha and
absolute derivative-weight errors at most 1e-10. Subtracting 0.01 from each
satellite in the example and adding 0.02 to the center preserves the first
two checks but changes \(M_2\) from 1.5 to 1.45 Ha².

For \(n\) input terms and at most \(b\) trials per interval, sorting and
solving cost \(O(n\log n+b r^2)\) work and \(O(n)\) storage. Ranking takes
one linear scan. Use small, well-conditioned Hartree models. Closely spaced
poles or extremely weak satellites can exceed float64 resolution or the
absolute residual tolerance. The solver rejects unresolved intervals.
There is no continuum, complex broadening, off-diagonal self-energy or
finite-momentum screening calculation here.

## Reproduce offline

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/fixtures/gw "$py" -B qc_research/gw-roots/pin.py
bash qc_research/check.sh gw-roots
```

[pin.py](pin.py) independently diagonalizes the small arrowhead with
NumPy `linalg.eigh` and squares the first eigenvector row. It uses float64
even for integer energies to preserve fractional couplings. It prints one
JSON line per case. This projects the same resolvent as
[dyson.roots](../fixtures/gw/dyson.py) and PySCF 2.15.1
`agf2/aux_space.py`, `SelfEnergy.get_greens_function`, retaining the whole
spectrum. For one pole, with \(d=\sqrt{(h-E)^2+4w}\), it additionally
checks \(x_\pm=(h+E\pm d)/2\) and \(Z_\pm=(1\pm(h-E)/d)/2\) to 1e-14.
The two Γ inputs use the analytic frequency 3/2 Ha, multiplier 4/3 and
integrals from [TestGW.test_two_levels](../fixtures/gw/test_gw.py).
The tests compare every energy and weight to the dense pins at absolute
1e-10 Ha and 1e-10 respectively, with zero relative tolerance.
