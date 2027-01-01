# Spin-summed CAS density checks

Use `rdm_residuals(gamma, Gamma, n)` on CPU to check a pair of active-space
reduced density matrices (RDMs) against an independently known electron count.
Run this example from the worktree root in Bash with the research environment
(Python and NumPy 2 or later).

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/cas-rdm "$py" -B - <<'PY'
from cas_rdm import rdm_residuals

# Two electrons in one spatial orbital give two ordered pairs.
errors = rdm_residuals([[2.0]], [[[[2.0]]]], n=2)
print(errors)
assert max(errors.contraction.max(), errors.electrons, errors.pairs) <= 1e-12
PY
"$py" -B qc_research/cas-rdm/pin.py
bash qc_research/check.sh cas-rdm
```

## Convention and interpretation

For $m>0$ orthonormal spatial orbitals, supply finite real arrays of shape
$(m,m)$ and $(m,m,m,m)$ and an integer $1\le N\le 2m$. NumPy masked arrays
are valid only when every entry is present. The check also rejects masked
entries in rows and blocks nested inside lists or tuples, even outside the
diagonal slices used for the sums. All quantities are dimensionless.
The [CI convention](../../include/atomiverse/cpu/scf/internal/ci_engine.h#L164-L171)
uses ordered pairs.

$$
\gamma_{pq}=\sum_\sigma\langle a^\dagger_{p\sigma} a_{q\sigma}\rangle,
\qquad
\Gamma_{pqrs}=\sum_{\sigma\tau}
\langle a^\dagger_{p\sigma}a^\dagger_{r\tau}a_{s\tau}a_{q\sigma}\rangle .
$$

Summing over $r=s$ inserts the number operator between creation and
annihilation. After $a_{q\sigma}$ acts, the state has $N-1$ electrons.
The three fields give absolute errors in the following identities.

| Field | Identity |
| --- | --- |
| `contraction[p,q]` | $\sum_r\Gamma_{pqrr}=(N-1)\gamma_{pq}$ |
| `electrons` | $\mathrm{tr}\,\gamma=N$ |
| `pairs` | $\sum_{pr}\Gamma_{pprr}=N(N-1)$ |

Each diagonal reduction reads the supplied density directly. This works even
for $N=1$ and avoids a factor of one half. Invalid inputs raise `ValueError`.
The float64 contraction takes $O(m^3)$ work and both counts together take
$O(m^2)$. Checking every entry for finiteness takes $O(m^4)$ work and a
temporary Boolean array. Conversion to float64 may also copy inputs.
Passing the checks alone cannot establish representability by a physical
state. The checker does not solve for orbitals or a CI vector.

## Independent checks

[The dense pin generator](pin.py) emits one JSON line per state with the
sector, integer determinants, both tensors and exact counts. Each term is
`[alpha_mask, beta_mask, amplitude]`. Alpha modes occupy the low $m$ bits
and beta modes the next $m$. In the occupation basis of size $D=2^{2m}$,
each annihilator is a Kronecker product with parity $Z$ on lower modes,
$|0\rangle\langle1|$ on the chosen mode and identity above it. For each
spin block the generator forms $u_p=a_{p\sigma}\Psi$ and
$v_{pr}=a_{r\tau}u_p$. It sums the inner products of $u_p,u_q$ and of
$v_{pr},v_{qs}$ over their spins, then divides by $\langle\Psi|\Psi\rangle$.
This evaluates the defining expectations independently of the contraction.
Dense operators require $O(mD^2)$ storage and the pair vectors and their
overlaps take $O(m^2D^2+m^4D)$ work. Integer arithmetic before normalization
is intended only for these tiny states.

The first two states have analytic densities for a doubly occupied orbital
and a single electron in $(|0\rangle-|1\rangle)/\sqrt{2}$.
For the correlated state, [the offline pin](pyscf.json) records PySCF 2.15.1
outputs for three orbitals, sector $(2,1)$ and CI rows
`[[2,0,0],[-1,0,0],[0,1,0]] / sqrt(6)` in increasing alpha and beta mask order.
The `gamma` field comes from `fci/direct_spin1.py` function `make_rdm1`
transposed. The `Gamma` field is the second output of `make_rdm12` with
`reorder=True`. The spin-free kernel `FCIrdm12kern_sf` in
`lib/mcscf/fci_rdm.c` uses products of spin-summed excitations.
With $E_{pq}=\sum_\sigma a^\dagger_{p\sigma}a_{q\sigma}$,
anticommutation gives $\Gamma_{pqrs}=\langle E_{pq}E_{rs}\rangle-
\delta_{qr}\gamma_{ps}$. The correction and particle-exchange averaging
are in `fci/rdm.py` function `reorder_rdm`. Tests read the saved output
without importing PySCF.

Tests use absolute tolerance $10^{-12}$, zero relative tolerance and reject
NaNs. Adding $10^{-4}$ to an off-diagonal pair entry and its symmetry
partners breaks the contraction while preserving the counts. Scaling both
densities by 1.01 preserves the contraction and introduces count errors of
0.03 electrons and 0.06 ordered pairs.
