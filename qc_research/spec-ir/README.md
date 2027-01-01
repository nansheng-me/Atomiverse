# Signed infrared dipole derivatives

This CPU research example takes a Cartesian dipole Jacobian, atomic masses,
mass-weighted modes and the net charge at a fixed origin. Run from the
worktree root with the interpreter selected by the research runner.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/spec-ir "$py" -B - <<'PY'
import numpy as np
from ir import derivatives

# Two point charges +1 and -1 e. Atom 1 moves along +x.
A = np.vstack((np.eye(3), -np.eye(3)))
L = np.array([[3, 0, 0, -2, 0, 0]]).T / np.sqrt(13)
W, G, residual = derivatives(A, [4, 9], L, charge=0)
print(G)  # [[0.60092521 0.         0.        ]] e/sqrt(u)
print(residual)  # zero 3 by 3 matrix in e
PY
bash qc_research/check.sh spec-ir
```

## Conventions and checks

Use finite real arrays with the same atom order throughout. Row `3*i+a` of
`A[3N,3]` holds ∂μ/∂Rᵢₐ in e, with xyz rows per atom and xyz dipole columns.
Supply positive masses in u and K orthonormal columns of `L[3N,K]` with
1 ≤ K ≤ 3N. The caller owns the ordering and mode normalization. The code
checks dimensions and values. Reversing a mode reverses its signed derivative.

For mass matrix M with each mass repeated three times, dR = M⁻¹ᐟ² L dQ.
The chain rule gives weighted rows Wᵢ = Aᵢ/√mᵢ and mode derivatives G = LᵀW,
both in e/√u. The CPU path broadcasts one scale per atom and uses one matrix
product, taking O(NK) work and O(N + K) output space. It forms no dense M
or translation projector.

A rigid displacement t changes the total dipole by qt for net charge q in e.
The third return value is the uncorrected residual Σᵢ Aᵢ − qI₃. Check all nine
entries before removing translations. Also Σᵢ √mᵢ Wᵢ = qI₃ and, with
Tᵢ = √(mᵢ/Σⱼmⱼ) I₃, TᵀW = qI₃/√Σⱼmⱼ.

For two point charges μ = q₁R₁ + q₂R₂, each Aᵢ = qᵢI₃. A stretch along unit
vector n with positive motion of atom 1 at fixed center of mass gives
√(m₁m₂/(m₁+m₂)) (q₁/m₁ − q₂/m₂) n. Tests check neutral and charged pairs
to 1e-12 absolute in each quantity's units. Two negative controls require
the same assertions to fail when using A in place of W or adding 1e-3 e
to a single off-diagonal derivative.

## Independent water reference

The regression reads [pin.json](pin.json). To regenerate it offline with
[pin.py](pin.py), set TMPDIR to the assigned scratch directory first.

```bash
set -euo pipefail
source <(grep '^py=' qc_research/check.sh)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "${TMPDIR:?Set TMPDIR to the assigned scratch directory}"
"$py" -B qc_research/spec-ir/pin.py > "$TMPDIR/pin.json"
"$py" -B -m json.tool "$TMPDIR/pin.json" >/dev/null
cp "$TMPDIR/pin.json" qc_research/spec-ir/pin.json
```

The geometry in Å and masses follow [water_frame](../../python/tests/test_hf_bindings.py#L378-L389).
PySCF 2.15.1 computes the closed-shell RHF/STO-3G Hessian at that fixed
geometry (`hessian/rhf.py`, `HessianBase.kernel`). In `hessian/thermo.py`,
`harmonic_analysis` removes translations and rotations and supplies Cartesian
dR/dQ in `norm_mode`. The first component above 1e-7 in magnitude is made
positive. Multiplying each atom's rows by √mᵢ once recovers L.

For each displacement, `gto/mole.py` (`Mole.set_geom_`) sets the coordinates
in bohr. In `scf/hf.py`, `kernel` reconverges the density and `dip_moment`
evaluates Σᵢ ZᵢRᵢ − Tr(P r) in e·bohr at the zero origin. Central differences
along nine Cartesian coordinates give A. Separate displacements along three
fixed whole modes give G directly. Halving 0.002 bohr or 0.002 bohr·√u must
change each derivative by at most 2e-6 e or 2e-6 e/√u. The pin stores the
finer results and both maximum changes.

The regression checks LᵀL = I and TᵀL = 0 to 1e-10, G to 5e-6 e/√u and
both neutral sums to 5e-6 e. The normalized translation bound divides that
last tolerance by √Σᵢmᵢ. All tolerances are absolute. This checks the
transformation for supplied tensors. It does not predict spectra, validate
an electronic response implementation or exercise a GPU.
