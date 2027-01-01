# Silicon GW gap sensitivity

Run the CPU report, independent reference and regression from the worktree root
in the offline research environment.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/gw-convergence/convergence.py
PYTHONPATH="$PWD/qc_research" "$py" -B qc_research/gw-convergence/pin.py
bash qc_research/check.sh gw-convergence
```

## Reading the report

[The scan](../fixtures/scan.csv) has seven measured settings. The JSON
`points` retain both gaps in eV and the minimum orbital weight. Each
`low` or `high` pair is `[bands, cutoff_Ry]`. In `bands.steps` the cutoff
stays fixed. In `cutoff_Ry.steps` the band count stays fixed. For either
the Kohn–Sham (KS) or linearized quasiparticle (QP) gap, a step from
the lower to the higher measured coordinate gives

\[
\mathrm{delta}=g(x_h)-g(x_l),\qquad
\mathrm{slope}=\frac{g(x_h)-g(x_l)}{x_h-x_l}.
\]

The keys inside `delta` and `slope` identify the input gap. Differences
are in eV and slopes use the enclosing `slope_unit` (eV/band or eV/Ry).
For example, at 12 bands, raising the cutoff from 12 to 16 Ry changes
the QP gap by about −0.618 eV (−0.154 eV/Ry). Both endpoints carry a
warning. Each `singletons` list identifies settings with no comparison
on that axis. The scan yields four band steps and three cutoff steps.

A point has `low_weight` when its minimum linearization factor over
**all** orbitals is strictly below 0.5. This threshold is a diagnostic
convention. A step inherits the warning from either endpoint. Five
points and six steps are flagged. The range check and warning use the
original decimal `min_Z`. For example, `0.49999999999999999` triggers
a warning even though its JSON value rounds to `0.5`. Exactly `0.5`
does not trigger a warning.
A weak orbital may lie away from the gap edges. Its linearization
factor differs in meaning from a dominant nonlinear Dyson root weight.

[report(lines)](convergence.py) accepts CSV text lines with unique
(bands, cutoff_Ry) pairs. It requires positive integer band counts,
positive finite cutoffs, finite
`ks_eV` and `linearized_QP_eV`, and finite `min_Z` in (0, 1]. It ignores
TDA columns. It parses once and sorts the same points in two orders,
then walks adjacent pairs in each group. For \(n\) points this costs
\(O(n\log n)\) time and \(O(n)\) space. There is no grid completion,
interpolation, GW solve or extrapolation in the report. These finite
Γ-point data cannot establish bulk or basis-set convergence.

## Independent checks

[The pin](pin.py) reads the original decimals, considers all unordered
pairs sharing exactly one coordinate, and rejects any pair with an
intervening point on its line. This cubic check produces the adjacent
pairs independently of grouping or sorting. It uses \(2\min Z < 1\)
and subtracts before dividing. In its edge arrays the order is KS, QP.

For a physical check, [solve, modes, poles and correlation](../fixtures/gw/gw.py)
use the real, closed-shell diagonal G₀W₀ model with direct RPA screening
on [the silicon archive](../fixtures/si.npz). With transition energies
\(D_{ia}=\epsilon_a-\epsilon_i\) and \(K_{ia,jb}=(ia|jb)\), the eigenpairs
of \(D^2+4\sqrt D K\sqrt D\) give \(U,\Omega^2\). Contracting \((pm|ia)\)
with \(\sqrt D U\Omega^{-1/2}\) gives \(V_{ms}\) for orbital \(p\).
The poles are \(P_{ms}=\epsilon_m-\Omega_s\) for occupied states and
\(\epsilon_m+\Omega_s\) for empty states. The fixture evaluates

\[
\Sigma_c(w)=\sum_{ms}\frac{2V_{ms}^2}{w-P_{ms}},\qquad
Z_p=[1-\Sigma'_c(\epsilon_p)]^{-1},\qquad
E_p=\epsilon_p+Z_p\left[-\sum_i(pi|ip)+\Sigma_c(\epsilon_p)-v_{xc,p}\right].
\]

The gap is the lowest empty energy minus the highest occupied energy,
using the original four occupied orbitals for both energy sets.
[EV](../fixtures/bse/bse.py) converts Hartree to eV. The 12-band archive
has no cutoff metadata. Agreement with the 12 Ry row checks the KS gap,
QP gap and minimum Z only. It cannot certify that cutoff or the other rows.

[Tests](test_convergence.py) require exact keys, signs and warnings.
Absolute tolerances are 1e-12 in the reported scan units, 1e-8 eV for
the dense gaps and 1e-9 for dense minimum Z, with zero relative tolerance.
Two controls require detection of a +0.01 eV QP error and a suppressed
warning at 12 bands and 16 Ry. They change only in-memory candidates.
