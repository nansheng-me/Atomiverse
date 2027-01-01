# Spin-resolved FLL double counting

For a collinear shell, `fll_shifts(n_up, n_down, u_ev, j_ev)` returns two
binary64 potentials in eV, in **(up, down)** order. Subtract each potential
from the corresponding impurity self-energy, so
$\Sigma_{\mathrm{corr},\sigma}=\Sigma_{\mathrm{imp},\sigma}-V_\sigma$.

Run this CPU example from the repository root in Bash.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/dmft-double-count "$py" -B - <<'PY'
from fll import fll_shifts

print(fll_shifts(4, 1, 4.0, 0.8))  # (15.2, 17.6) eV
PY
```

Supply finite real $U,J$ in eV and nonnegative integer counts. Boolean and
fractional counts are invalid. The caller must ensure each count fits the
shell. This CPU research calculation covers the static fully localized
limit (FLL) shift only. It excludes orbital-dependent interactions,
noncollinear spins, fractional occupations and a self-consistent DMFT solve.

## Energy and sign

For $a=n_\uparrow$, $b=n_\downarrow$ and $N=a+b$, the FLL energy
(Czyżyk and Sawatzky, *Phys. Rev. B* **49**, 14211, 1994) is

$$
E=\frac{U}{2}N(N-1)-\frac{J}{2}[a(a-1)+b(b-1)].
$$

Differentiate at fixed opposite-spin count to obtain
$V_\sigma=U(N-1/2)-J(n_\sigma-1/2)$. Both spins share the Coulomb term.
The function evaluates $2V_\sigma=U(2N-1)-J(2n_\sigma-1)$ using exact
ratios of the binary64 inputs. It halves the difference and rounds each
shift once. This preserves small differences between large products and
finite shifts even when the individual terms overflow. At the upper limit, a
magnitude less than half a spacing above the largest finite value rounds
back to that value. At the midpoint and beyond, the function returns
signed infinity.

For fixed shell capacity the calculation takes constant time and space
per shell. The splitting is
$V_\uparrow-V_\downarrow=-J(a-b)$. A one-electron addition energy samples
the slope half a step away from the requested filling.

## Independent check

In the same shell, run the pin generator and the scoped tests.

```bash
"$py" -B qc_research/dmft-double-count/pin_fll.py
bash qc_research/check.sh dmft-double-count
```

The generator counts $ab$ opposite-spin pairs at $U$ and
$\binom{a}{2}+\binom{b}{2}$ parallel pairs at $U-J$ with `math.comb` and
exact `Fraction` arithmetic. For each spin it varies that count $t$ only.
At interior fillings the slope is $[E(t+1)-E(t-1)]/2$. At the empty and
full boundaries it uses $[-3E(t)+4E(t+s)-E(t+2s)]/(2s)$ with $s=1$ at
zero and $s=-1$ at five. Both formulas differentiate a quadratic exactly
and sample only allowed integer occupations.

Each JSON line gives the inputs, the exact pair as rational strings in
`shifts_ev` and the absolute tolerance in eV. The regression covers all
36 spin pairs in a five-orbital shell for each $(U,J)$ in eV of
$(0,0)$, $(4,0)$, $(4,0.8)$ and $(5,1.8)$. The last two share $U-J$
but yield distinct FLL potentials. The tests require both finite binary64
components to agree within $10^{-12}$ eV with zero relative tolerance,
allowing for rounding over this bounded grid.

The cancellation test uses $U=2^{53}-1$ eV and $J=2^{53}-2$ eV with
five electrons of the same spin. The occupied shift is $4.5(U-J)=4.5$ eV
in either spin order. Rounding $4.5U$ and $4.5J$ separately would give
identical products and erase the shift.

Separate checks cover overflow in the Coulomb term, exchange term or both,
in both spin orders. For $(a,b)=(3,2)$, $U=2^{1022}$ eV and $J=U/2$,
the Coulomb term $4.5U$ overflows but the shifts $3.25U$ and $3.75U$ fit.

The local DMFT fixture's `local_matrix` consumes a supplied self-energy.
The GPW `dudarev_energy_potential` and PySCF 2.15.1
`pyscf.pbc.dft.kukspu._add_Vhubbard` use the combined $U-J$ correction.
None of these provides the separate shifts checked here.

## Negative control

Run this command separately in the same shell. It checks the polarized
example first, then replaces both values by their mean of 16.4 eV.
Expect exit status 1 and an assertion failure on both components, each
off by 1.2 eV.

```bash
PYTHONPATH=qc_research/dmft-double-count "$py" -B -c 'from test_fll import assert_shifts, polarized_case; assert_shifts(*polarized_case())'
```
