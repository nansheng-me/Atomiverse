# Water isotope shifts at fixed geometry

Compute the harmonic redshift and frequency ratio for each H₂O vibration
after replacing both protons with deuterons. This CPU research example keeps
the nuclear charges, geometry and Cartesian Hessian fixed. Only the three
masses enter the second solve. The calculation assumes a bent triatomic
with three stable, distinguishable modes in a common Cartesian frame.
It excludes geometry relaxation, anharmonicity, intensities and mode
tracking within degenerate subspaces.

## Run from the worktree root

The solver uses NumPy. The scoped runner also checks for SciPy. PySCF is
only needed to regenerate the pin.

```bash
set -euo pipefail
source <(grep '^py=' qc_research/check.sh)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash qc_research/check.sh spec-isotopes
PYTHONPATH=qc_research/spec-isotopes "$py" -B - <<'PY'
import json
from pathlib import Path
from isotopes import BentTriatomic, isotope_shifts, match_modes

ref = json.loads(Path("qc_research/spec-isotopes/reference.json").read_text())
water = BentTriatomic(ref["xyz_angstrom"], ref["hessian_Eh_bohr2"])
h = water.spectrum(ref["masses_u"]["H"])
d = match_modes(h, water.spectrum(ref["masses_u"]["D"]))
shift, ratio = isotope_shifts(h.frequency_cm, d.frequency_cm)
print("H (cm^-1), D (cm^-1), H-D (cm^-1), D/H")
for row in zip(h.frequency_cm, d.frequency_cm, shift, ratio, strict=True):
    print(*row)
PY
```

## Reduced eigenproblem

Use float64 arrays in O, H, H order, with xyz contiguous for each atom.
Supply coordinates in Å (3 × 3), positive masses in u (3,) and a symmetric
Cartesian Hessian $K$ in $E_h/a_0^2$ (9 × 9). The solver averages the two
triangles after checking absolute symmetry to $10^{-12}$.

The rows of $B$ differentiate the two O–H lengths and the H–O–H angle
in radians. Let $u,v$ point along the bonds from O to H, with unit length,
and let $n=(u\times v)/\lVert u\times v\rVert$. The length gradients on
the respective H atoms are $u,v$. The angle gradients on the two H atoms
are $(u\times n)/r_1$ and $(n\times v)/r_2$. Each row assigns O the
negative sum of the H contributions. These transverse angle derivatives
retain the bend as the angle approaches $\pi$, where the H–H distance
gradient becomes dependent on the two stretches. The solver subtracts
O from each H position and forms the plane normal in NumPy `longdouble`.
This preserves small offsets where `longdouble` has more precision than
float64. The input coordinates must resolve the plane. The rank check and
eigensolve use float64. Bond matrices of numerical rank below two are rejected.

With $M$ the diagonal matrix of masses repeated over xyz, compute the thin
QR factorization $M^{-1/2}B^T=QR$ and set $X=M^{-1/2}Q$. Every rigid
displacement $r$ leaves lengths and angles unchanged, so $Br=0$ and
$r^TMX=0$. The three rows of $B$ are independent for a bent molecule.
Thus $X$ spans the vibrational space and $X^TMX=I$, even away from a
stationary geometry.

For Cartesian modes $V=XA$, solve

$$
(X^TKX)A=A\,\mathrm{diag}(\lambda),\qquad
\tilde\nu=\frac{\sqrt{\lambda E_h/(u a_0^2)}}{2\pi\,100c}.
$$

The conversion uses SI values from the vibrational constants in
[the CPU header](../../include/atomiverse/cpu/vibration/nist_constants.h).
The Hessian and internal-coordinate gradients are reused. With $n=9$ coordinates
and $p=3$ vibrations the QR and dense projection cost $O(n^2p+np^2)$
per mass set and the symmetric eigensolve costs $O(p^3)$.

A backend supplies a `Spectrum` with wavenumbers in cm⁻¹ and Cartesian
mode columns $V$ of shape (9, 3), with $V^TMV=I$. To compare different
mass metrics, normalize each column to Euclidean length one. Then
`match_modes` maximizes the total squared dot product across a one-to-one
assignment by scoring all six permutations of the three modes. It rejects
ties within $10^{-12}$ of the best total and matched
squared overlaps at or below $10^{-12}$. Signs and frequency ranks do
not enter the score. The returned D columns and frequencies share H order.

## Independent offline reference

Run the following in the same shell, with `TMPDIR` set to the assigned
scratch directory. The pin writes one finite JSON object to stdout.

```bash
mkdir -p "${TMPDIR:?Set the assigned scratch directory}"
"$py" -B qc_research/spec-isotopes/pin.py > "$TMPDIR/reference.json"
"$py" -B -m json.tool "$TMPDIR/reference.json" > qc_research/spec-isotopes/reference.json
```

[The pin](pin.py) takes the geometry from
[water_frame](../../python/tests/test_hf_bindings.py#L378-L389).
It runs PySCF 2.15.1 neutral singlet RHF/STO-3G with SCF tolerance
$10^{-12}$ and coupled-perturbed tolerance $10^{-10}$. The analytic
Hessian in `pyscf/hessian/rhf.py` combines electronic derivatives,
orbital response and nuclear repulsion. The two calls to
`pyscf/hessian/thermo.py::harmonic_analysis` use the same Hessian with
O = 15.994915, H = 1.007825 and D = 2.014102 u. Each projects out
mass-weighted translations and rotations using QR and diagonalizes
the remaining subspace.

The pin labels each isotope independently. It displaces the geometry
by ±$10^{-5}$ bohr along each Euclidean unit mode and takes centered
differences of the two bond lengths and the angle in radians. The
largest magnitude among $(dr_1-dr_2)/\sqrt{2}$, $(dr_1+dr_2)/\sqrt{2}$
and $r_{OH}\,d\theta$ identifies antisymmetric stretch, symmetric stretch
or bend. Each label must occur exactly once.

The regression requires identical labels and positive shifts. Absolute
limits are $10^{-6}$ cm⁻¹ for frequencies, $2\times10^{-6}$ cm⁻¹ for
shifts, $10^{-9}$ for ratios and $1-|\cos|^2$ mode errors, and $10^{-10}$
for mass orthonormality. Two nearly linear cases place O at the
origin and H at $(\pm 1,0,e)$ Å for $e=10^{-7}$ and $10^{-12}$. A third
case rotates the smaller bend and translates the H midpoint to the origin.
Two components of the O position are then $\pm 2^{-54}$ Å, small enough
to vanish during float64 bond subtraction. Each synthetic Hessian has
six rigid zero modes. Its three positive roots in
the full mass-weighted Cartesian problem give independent frequencies
for both isotopes. Frequencies, matched shifts, ratios and mass
orthonormality must satisfy the same bounds as for water.

Controls leave H masses unchanged or exchange
the two D stretches. Both must fail the paired comparison.
[The separate fixture](../fixtures/isotopes.csv) supplies frequencies
and arithmetic but no Hessian or mode vectors. Its three labeled rows
check shifts to $10^{-9}$ cm⁻¹ and ratios to $10^{-12}$ independently.
