# Detecting false CCSD convergence

This CPU research diagnostic checks a **supplied closed-shell CCSD state**. A
stalled iteration can repeat the same energy and amplitudes while the projected
equations still have a large defect. Evaluate the state you intend to accept,
including any mixing or extrapolation.

Run this from the checkout root with the scoped runner's Python environment.

```bash
set -euo pipefail
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=qc_research/cc-residual "$py" -B - <<'PY'
import numpy as np
from residual import CCSDResidual

h = np.diag([0., 1., 1., 2.])
h[0, 3] = h[3, 0] = 0.2
check = CCSDResidual(h, energies=[0., 1.], nocc=1)
r = check.evaluate([[0.]], [[[[0.]]]])
print(r.doubles.item(), r.by_denominator, r.by_gap)
PY
```

For this stalled pair the signed double is 0.2 Ha. The dimensionless maxima
are `[0, 0.1]` and `[0, 0.2]` in singles, doubles order. At pair amplitude
$t$ the energy is $Vt$ and the doubles equation is $V+\Delta t-Vt^2$.
The root connected to the reference is
$-2V/(\Delta+\sqrt{\Delta^2+4V^2})$ for positive $\Delta$.
The analytic test checks it to $10^{-12}$ Ha and uses the same residual
criterion to reject the stalled state specifically on doubles.

## Inputs and outputs

Use real, finite arrays converted to float64. Supply the same orbital ordering,
phases and energy unit for all inputs. The pin uses Hartree.

- `energies` contains the $o$ occupied Fock diagonal entries first, then $v$
  virtual entries. Both spaces must be nonempty. Every virtual energy must
  exceed every occupied energy.
- `h` is the symmetric electronic Hamiltonian for $o$ alpha and $o$ beta
  electrons in these spatial orbitals. For each spin, sort occupation bit
  strings by increasing integer value, orbital zero at the low bit. Alpha
  is the outer index and beta the inner. The reference is first. With
  $M=\binom{o+v}{o}^2$, the matrix has shape $(M,M)$.
- `evaluate(t1, t2)` accepts shapes `(o,v)` and `(o,o,v,v)` with exact
  simultaneous pair symmetry $t_{ij}^{ab}=t_{ji}^{ba}$. Both arrays may
  carry the same nonempty leading batch axis. Reuse the evaluator across
  candidates with the same Hamiltonian and orbital energies.
- `singles` and `doubles` have the input amplitude shapes and carry signed
  projections in the input energy unit. `by_denominator` and `by_gap` end in
  a length-two axis, preserving any batch axis. For each rank they give
  $\max_\mu |R_\mu/D_\mu|$ and $\max_\mu |R_\mu|/g$, respectively, with
  $D_{ia}=\epsilon_i-\epsilon_a$, $D_{ijab}=D_{ia}+D_{jb}$ and
  $g=\min_{ia}(-D_{ia})$.

Both scales are invariant under a common positive energy rescaling.
The common gap makes defects at large individual denominators visible.
It can be very stringent for small gaps. This research convention leaves
acceptance to the caller. The tests require all four maxima below $10^{-8}$.
A small residual alone cannot select the physical root or bound the energy error.

## Projection and cost

With $E_{ai}=\sum_\sigma a^\dagger_{a\sigma}a_{i\sigma}$, use

$$
T=\sum_{ia}t_i^a E_{ai}+\tfrac12\sum_{ijab}t_{ij}^{ab}E_{ai}E_{bj},
\qquad R_\mu=\langle\Phi_\mu|e^{-T}He^T|\Phi_0\rangle .
$$

The projected bras are signed alpha singles and alpha-beta doubles. Each
move contributes a minus sign per occupied orbital strictly between its
endpoints in that spin string. Commuting pairs occur once after symmetry
cancels the half. Distinct same-spin paths combine with their exchange signs.

The evaluator subtracts $H_{00}I$ from a private copy of $H$ before
multiplication. Since $e^{-T}I e^T=I$, this changes only the reference
projection and keeps a large energy offset from masking small residuals.
The pair test checks both doubles maxima exactly at offsets of 0 and
−1024 Ha and requires rejection in both cases. Energy differences must
still be representable in the supplied float64 data.

The evaluator caches a sparse map from amplitudes to CSR matrix entries.
Starting at $w_0=\Phi_0$, form $w_k=T w_{k-1}/k$ through
$K=2\min(o,v)$. Every term in $T$ raises excitation rank, so this gives
the exact finite exponential on the reference. Multiply the stacked sums by
$H-H_{00}I$ once. For each resulting column $y$, only $y-Ty+T^2y/2$ can contribute
at ranks one and two. With $L$ signed routes the setup sorts $O(L)$ entries.
For $B$ states, evaluation costs $O(B[M^2+K L])$ and storage is
$O(M^2+B[M+L])$. The dense Hamiltonian and combinatorial sector size limit
this to small systems. There is no iterative solver, open-shell or complex
support, or device execution here.

## Offline reference and checks

```bash
bash qc_research/check.sh cc-residual
```

The tests read the committed pin and require only NumPy and SciPy. To
regenerate it offline with PySCF 2.15.1, set `TMPDIR` to the assigned scratch
directory and run from the checkout root.

```bash
set -euo pipefail
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "${TMPDIR:?Set TMPDIR to the assigned scratch directory}"
"$py" -B qc_research/cc-residual/pin.py > "$TMPDIR/pin.json"
"$py" -B -m json.tool "$TMPDIR/pin.json" > /dev/null
cp "$TMPDIR/pin.json" qc_research/cc-residual/pin.json
```

The pin uses neutral singlet H₄/STO-3G on the z axis at 0, 0.74, 2.70 and
3.51 Å, all electrons. RHF and full unshifted RCCSD must converge at energy
tolerances of $10^{-12}$ Ha and RCCSD amplitude tolerance $10^{-11}$.
PySCF's `cc/rccsd.py` (`RCCSD.ao2mo`, `update_amps`) and
`cc/rintermediates.py` implement the restricted equations of Hirata et al.,
J. Chem. Phys. **120**, 2581 (2004), Eqs. 35–45. With diagonal terms moved
to the left, the unmixed Jacobi update is $J=B/D$, hence $R=D(J-t)$.
The pin recomputes this update at a seeded asymmetric trial and the solved
state. The packed norm in `cc/ccsd.py` (`kernel`) precedes mixing and can
describe an earlier candidate.

Independently, `fci/direct_spin1.py` (`pspace`) supplies all 36 determinants
in verified address order. `fci/cistring.py` (`gen_linkstr_index`) supplies
signs for a dense transform with SciPy `linalg.expm`. The generator requires
agreement before emitting data. The tests check each signed component against
both references to $10^{-10}$ Ha and each dimensionless maximum against
the Jacobi reference to $10^{-10}$ absolute, with zero relative tolerance.
