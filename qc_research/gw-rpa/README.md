# Finite-q independent-particle polarizability

This CPU research example computes the full complex matrix of the per-cell
response $\chi^0(q,iu)$ in a fixed orthonormal auxiliary basis. It assumes an
insulator with doubly occupied spatial orbitals and time-reversal pairing of
the two poles. The caller supplies the transition amplitudes for one momentum
transfer. The example stops before dielectric inversion, integration or GW
self-energy evaluation.

## Run from the repository root

The calculation and tests need NumPy. Only pin generation needs PySCF.
The commands use the local interpreter selected by the research runner.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/gw-rpa "$py" -B - <<'PY'
import numpy as np
from polarizability import polarizability

energies = [[-0.5, 0.5], [-0.4, 0.7], [-0.4, 0.7]]
amplitudes = np.array([[1, 1j], [0.5, 1], [1j, 0.25]])[:, :, None, None]
chi = polarizability(energies, 1, 1, amplitudes, [0.0, 0.17])
assert chi.shape == (2, 2, 2)
print(chi[0])
PY
bash qc_research/check.sh gw-rpa
```

## Inputs and calculation

For a uniform ring of $K$ points in reciprocal-lattice order, integer
`shift` means $q=\mathrm{shift}/K$ in reciprocal lattice units. Positive,
negative and wrapped shifts are allowed. The destination of each $k$ is
$j=(k+\mathrm{shift})\bmod K$. Supply real orbital energies of shape
`[K,O+V]` in Ha, with the first `nocc` ($O$) bands occupied and $V$ empty,
and a real vector of $F$ frequencies $u$ in Ha. The dimensionless complex
`amplitudes[k,P,i,a]` have shape `[K,A,O,V]` with auxiliary index $P$ and
virtual index $a$ starting at zero. Use consistent phases and the same
auxiliary basis across the mesh. The caller is responsible for these
symmetries and the correspondence of the amplitudes to the shift.

For $\Delta=\epsilon_{j,O+a}-\epsilon_{k,i}>0$, the paired poles give
$2[(iu-\Delta)^{-1}-(iu+\Delta)^{-1}]=-4\Delta/(u^2+\Delta^2)$ including
spin. The returned complex128 array has shape `[F,A,A]` and units Ha⁻¹.

$$
\chi^0_{PQ}(q,iu) = -\frac{4}{K}\sum_{k,i,a}
\frac{\Delta}{u^2+\Delta^2}L_{kPia} L_{kQia}^* .
$$

The CPU path reshapes each contiguous k block to $A\times OV$, reuses its
adjoint and gaps across frequencies and scales columns before multiplying.
The cost is $O(FKA^2OV)$ with $O(AOV+A^2)$ contraction scratch space for
one k point and frequency, excluding inputs, conversions and output.
There are no fractional occupations, intraband terms, nonuniform weights or
general three-dimensional mesh mappings.

## Offline reference and regression

The reference uses Zhu and Chan, Eq. 24 (DOI 10.1021/acs.jctc.0c00704).
In PySCF 2.15.1, `pbc/gw/krpa.py` (`get_rpa_ecorr` and
`get_kconserv_ria_efficient`) and `pbc/gw/krgw_ac.py` (`get_sigma`) use
$-k+j+k_L=G$, so $k_L=-q$. The latter module's `get_rho_response` normally
forms $PV$ with Coulomb-weighted factors. Supplying dimensionless factors
instead selects the unit-metric projection of $\chi^0$.

The pin uses $k=(0,1/3,2/3)$, $q=1/3$, explicit destinations `[1,2,0]`,
two occupied and two virtual bands, three complex channels and
$u=(0,0.17,1.2,10)$ Ha. To regenerate it offline from the root, run

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/gw-rpa/pin.py > qc_research/gw-rpa/reference.json
```

The scalar reference sums the two complex fractions separately with explicit
k pairs. Both the scalar and CPU results must match every pinned entry with
absolute tolerance $2\times10^{-14}$ Ha⁻¹ and zero relative tolerance on this
deck. The CPU matrices must be Hermitian and negative semidefinite within the
same tolerance. Holding the factors fixed and setting the shift to zero must
fail the same comparison by more than $10^{-6}$ Ha⁻¹ in at least one entry.
