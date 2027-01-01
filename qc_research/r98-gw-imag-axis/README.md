# Bare GW response on the imaginary axis

This CPU research example evaluates the full complex independent-particle
response in a unit auxiliary metric before dielectric inversion. It uses the
[finite-q input and PySCF matrices](../gw-rpa/reference.json) from revision
`8d40f81` (Git blob `3188c58dd305d709ef6a5a3cb8c079c2bcc889e2`). The shift
is one mesh point at q = 1/3. Three k points with two occupied and two
virtual orbitals each give 12 gaps from 0.6 to 1.9 Ha. Each transition has
three dimensionless auxiliary amplitudes.

## Reproduce offline

Run from the worktree root in the prepared Python 3.12 environment. The first
pipeline optionally replays the [original generator](../gw-rpa/pin.py)
with PySCF 2.15.1 without writing the fixture.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/gw-rpa/pin.py | cmp - qc_research/gw-rpa/reference.json
"$py" -B qc_research/r98-gw-imag-axis/pin.py
bash qc_research/check.sh r98-gw-imag-axis
```

The local [pin](pin.py) writes one JSON object to stdout. Each matrix stack
has separate real and imaginary arrays. `chi0` follows `frequencies_Ha`,
`moments` follows `moment_orders`, and the residuals follow `tail_Ha`.

Supply real orbital energies and a vector of finite real frequencies `u`
in Ha. For χ₀(8i), pass `[8]`. The response accepts zero, while
`scaled_remainder` requires positive frequencies. Complex energies or
frequencies raise `ValueError`, including complex scalars in NumPy object
arrays. Amplitudes may be complex.

To evaluate the same input on the CPU after setting `py` above, run

```bash
PYTHONPATH=qc_research/r98-gw-imag-axis "$py" -B - <<'PY'
import json
import numpy as np
from imag_axis import ImaginaryAxis
from pin import REFERENCE

data = json.loads(REFERENCE.read_text())
v = np.array(data["amplitudes_real"]) + 1j * np.array(data["amplitudes_imag"])
axis = ImaginaryAxis(data["energies_Ha"], data["shift"], v)
print(axis.response([0, 8]))
print(axis.moments())
print(axis.scaled_remainder([8, 16, 32, 64]))
PY
```

## Pole sum and stable subtraction

For transition \(t=(k,i,a)\), let \(j=(k+\mathrm{shift})\bmod N_k\),
\(d_t=\epsilon_{ja}-\epsilon_{ki}>0\) and \(v_t=L[k,:,i,a]\).
The spin-summed pole difference is
\(2/(iu-d_t)-2/(iu+d_t)=-4d_t/(u^2+d_t^2)\). Thus

\[
\chi_0(iu)=-\frac{4}{N_k}\sum_t\frac{d_t v_t v_t^\dagger}{u^2+d_t^2},
\qquad M_p=\frac{4}{N_k}\sum_t d_t^p v_t v_t^\dagger,
\quad p=1,3,5,7.
\]

This is the contraction in PySCF 2.15.1
`pyscf/pbc/gw/krgw_ac.py`, `get_rho_response` (lines 171–218, called at
548), [Eq. 24](https://doi.org/10.1021/acs.jctc.0c00704). The
[Dyson test](../fixtures/gw/test_gw.py) checks the same bare spin factor.
The real Γ-point screened modes describe a different observable.

For positive \(u\), polynomial division gives \(R_1=\chi_0+M_1/u^2\) and
\(R_2=R_1-M_3/u^4\), with

\[
u^6R_2=-\frac{4}{N_k}\sum_t\frac{d_t^5 v_t v_t^\dagger}{1+d_t^2/u^2}.
\]

The [CPU calculation](imag_axis.py) evaluates this expression directly to
avoid amplifying subtraction error by \(u^6\). It packs complex128 columns
in k, i, a order once, caches the adjoint and float64 squared gaps, and
multiplies by squared gaps to advance odd powers. For A auxiliaries,
T transitions and a batch of B weights, weighted matrix multiplication
costs O(B A² T) operations and O(B A T) temporary space plus the output.

Independently, the pin uses the explicit destinations [1, 2, 0] and the
two residues of the original generator's `explicit_sum`. It parses decimal
tokens as fractions, sums the real and imaginary products separately and
subtracts the exact moments before rounding. No fitted coefficients enter.

## Checks and limits

The [tests](test_imag_axis.py) require finite Hermitian matrices and use
absolute errors with zero relative tolerance and no matching NaNs.

| Quantity | Frequencies in Ha | Absolute tolerance |
| --- | --- | --- |
| Response against PySCF | 0, 0.17, 1.2, 10 | 2 × 10⁻¹⁴ Ha⁻¹ |
| Response, R₁ and R₂ against rational sums | 8, 16, 32, 64 | 2 × 10⁻¹⁴ Ha⁻¹ |
| Moment of order p | independent of frequency | 10⁻¹³ Haᵖ |
| Stable u⁶R₂ against exact subtraction | 8, 16, 32, 64 | 10⁻¹³ Ha⁵ |
| Explicit float64 subtraction scaled by u⁶ against stable result | 8, 16, 32, 64 | 2 × 10⁻⁸ Ha⁵ |

The leading powers of χ₀, R₁ and R₂ are u⁻², u⁻⁴ and u⁻⁶. Each subtraction
must reduce the maximum entry magnitude. The scaled errors relative to
−M₁, M₃ and −M₅ decrease on doubling u. Each error matrix, up to sign,
is a positive sum of outer products bounded by the next moment divided
by u². Its maximum entry magnitude is bounded by the trace of that bound.
In particular, max|u⁶R₂ + M₅| ≤ tr(M₇)/u² + 10⁻¹³ Ha⁵ including roundoff.
Reversing the M₃ sign at 8 Ha must fail the same comparison and miss the
fixed reference by more than 10⁻³ Ha⁻¹.

This deterministic finite spectrum tests the cyclic, gapped model only.
It gives no material prediction, metallic limit, screened self-energy,
device result or performance estimate.
