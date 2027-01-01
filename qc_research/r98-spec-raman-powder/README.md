# Polarized Raman powder averages

Use `raman.powder` for an isotropic ensemble at 90° scattering with linearly
polarized incident light. Supply real symmetric derivatives of **static
polarizability volume**, one per normal mode. This CPU example starts with
the derivatives. It omits the electronic response calculation, resonance,
frequency and population factors, and absolute cross sections.

## Run from the worktree root

In the prepared offline environment, run the example, print the independent
reference as one JSON object and run the scoped tests.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-spec-raman-powder
d=qc_research/$slug
PYTHONPATH="$d" "$py" -B - <<'PY'
from raman import powder

mixed = [[2, 1, -1], [1, 1, 1], [-1, 1, 0]]
result = powder([mixed], length_unit="angstrom")
print(result["S"][0], result["rho"][0])  # about 10.11566 and 0.38710
PY
"$py" -B "$d/pin.py"
bash qc_research/check.sh "$slug"
```

Input has shape `(M, 3, 3)`. Each tensor is D = dα/dQ with α in bohr³ and
Q in √u·bohr. The calculation uses float64 and accepts symmetry differences
up to 16 machine epsilons times the largest absolute entry in each mode.
Each output array follows the input mode order. Choose `length_unit="bohr"`
(default) or `"angstrom"` for output length L.

| Key | Meaning | Unit |
| --- | --- | --- |
| `a` | Signed mean derivative | L²/√u |
| `gamma2` | Squared anisotropy γ² | L⁴/u |
| `VV`, `VH` | Parallel and crossed intensities | L⁴/u |
| `S` | Raman activity | L⁴/u |
| `rho` | Polarized depolarization ratio VH/VV | Dimensionless |

Zero D gives zero intensities and undefined ρ (NaN in the array, null in
JSON). Reversing the mode sign flips only a. Proper rotations preserve all
six outputs.

## Why the two calculations agree

For incident polarization n and perpendicular analyzer m in molecular
coordinates, the amplitudes are A = nᵀDn and B = mᵀDn. Average **intensities**
before dividing. The pin computes a = ⟨A⟩, VV = ⟨A²⟩, VH = ⟨B²⟩, γ² = 15 VH
and S = 45(VV + VH).

On the CPU, a = tr(D)/3 and γ² = (3/2) ‖D − aI‖²_F. The isotropic fourth
moment of n gives VV = [(tr D)² + 2 tr(D²)]/15 = a² + 4γ²/45.
At fixed n, ⟨mmᵀ⟩ = (I − nnᵀ)/2, so VH = [tr(D²)/3 − VV]/2 = γ²/15.
Hence S = 45a² + 7γ² and ρ = 3γ²/(45a² + 4γ²) for VV > 0.
For ρ, divide each nonzero D by its largest absolute entry before unit
conversion and squaring. The common squared scale cancels, so ρ remains
defined even when the reported intensities round to zero. For example,
diag(4 × 10⁻¹⁶¹, 0, 0) gives ρ = 1/3 in both units despite subnormal VV and VH.
The dimensional outputs use the original tensor in the requested units.
This takes O(M) work and storage for M modes.

The independent pin uses NumPy 2.6.0 `polynomial.legendre.leggauss` for
z = cos θ and endpoint-free uniform azimuth φ and roll ψ. With s = √(1 − z²),

- n = (s cos φ, s sin φ, z)
- eθ = (z cos φ, z sin φ, −s) and eφ = (−sin φ, cos φ, 0)
- m = eθ cos ψ + eφ sin ψ

The normalized Haar weight is w_z/(2 Nφ Nψ). Squared amplitudes have angular
harmonics through order four, so five samples per periodic angle suffice.
After those averages, the remaining polynomial in z has degree at most
four, covered by three Legendre nodes. NumPy `einsum` contracts the vectors
directly on a shared grid of G orientations. Work and storage are O(MG).

## Regression and controls

The models are 2I, diag(1, −1, 0), unit symmetric xy shear, zero and the
mixed tensor above. The first three give polarized ratios 0, 3/4 and 3/4.
The mixed case gives a = 1, γ² = 12, VV = 31/15, VH = 4/5, S = 129 in
bohr-based units and ρ = 12/31. Tests compare both channels separately on
3 × 5 × 5 and 5 × 9 × 9 grids within 2e−13 absolute. With two z nodes the
mixed channels shift to 13/6 and 3/4 and must fail that comparison.

PySCF 2.15.1 `pyscf/data/nist.py` supplies b = 0.52917721092 Å/bohr.
The pin scales α by b³ and Q by b independently. The CPU scales D by b²,
so squared quantities scale by b⁴ and ρ stays fixed. Mixed S becomes
10.115660429974211 Å⁴/u. Scaling D by b³ must fail the same activity check.
Direct and analytic comparisons use absolute and relative tolerances of
2e−13 in the reported units, with absolute tolerance alone for ratios.

The isotope fixture gives scalar activities only, which cannot determine
both channels. PySCF's `hessian.thermo.harmonic_analysis` supplies modes.
The orientational integral provides the independent channel reference here.
