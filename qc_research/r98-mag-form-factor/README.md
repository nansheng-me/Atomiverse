# Polarized magnetic neutron scattering

This CPU research example computes elastic scattering from static point
moments at selected Cartesian wave vectors. It holds the neutron spin axis
fixed along laboratory z, including when the scattering vector reverses.

## Run the two-site example

From the checkout root, use the scoped interpreter with NumPy available.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/r98-mag-form-factor "$py" -B - <<'PY'
import numpy as np
from mag_form_factor import magnetic_scattering

q = np.pi / 2 * np.array([[0, 0, 1], [0, 0, -1]])
positions = [[0, 0, 0], [-1, 0, 1]]
moments = [[1, 0, 2], [0, 1, -1]]
t, intensity, channels = magnetic_scattering(q, positions, moments)
print(t.round(12))
print(intensity)
print(channels.round(12))
PY
```

For the first reflection the incident +z beam scatters entirely into −z
with intensity 4. Reversing the reflection swaps the spin-flip channels.
Both unpolarized intensities are 2.

Supply nonempty arrays of B wave vectors (B, 3) in inverse bohr and S
positions and moments (each S, 3) in bohr and a common moment unit,
respectively. The optional fourth argument `form_factors` defaults to 1.
It accepts a shared scalar, S site factors, or a (B, S) table of factors
evaluated at the requested reflections. All inputs must be real and finite.
Zero Q has no defined transverse plane and raises `ValueError`.

The outputs in reflection order are the complex transverse vector (B, 3),
unpolarized intensity (B,) and spin intensities (B, 2, 2). Rows are outgoing
spin and columns are incident spin, each ordered +z, −z. Intensities are in
squared moment units for dimensionless factors. The model omits nuclear
scattering, absolute cross-section prefactors and thermal motion. It does
not infer ion form factors or moments from atomic species.

## Calculation

For each reflection, write $u=Q/|Q|$ and $w_s=\exp(-iQ\cdot r_s)$.
The transverse projector $P=I_3-uu^T$ acts linearly on the weighted moments.
It can therefore act once on the coherent sum,

$$
F=\sum_s w_s f_s m_s,\qquad
T=F-u(u\cdot F)=\sum_s w_s f_s Pm_s.
$$

The CPU implementation forms the complex128 weights in a B by S array,
multiplies by the moments and removes the longitudinal component row by
row. Work and temporary storage scale as $O(BS)$, with no dense projector
per reflection. Large sets of reflections can be split into batches.

The spin amplitude $A=T\cdot\sigma$ in the z basis gives

$$
C_{fi}=|A_{fi}|^2,\qquad C=
\begin{pmatrix}
|T_z|^2 & |T_x-iT_y|^2 \\
|T_x+iT_y|^2 & |T_z|^2
\end{pmatrix}.
$$

The unpolarized intensity $I=T^\dagger T$ equals half the sum of all four
channels because averaging over incident spin cancels the cross terms.
Translating all sites by $d$ multiplies $T$ by $\exp(-iQ\cdot d)$ and
leaves every intensity unchanged.

## Independent checks

Run `bash qc_research/check.sh r98-mag-form-factor` from the checkout root.
To regenerate the reference with the scoped interpreter and PySCF, run

```bash
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-mag-form-factor/pin.py
```

The pin uses a cubic cell of side 4 bohr, so $Q=(\pi/2)(h,k,l)$.
The two H labels provide the example coordinates only. PySCF 2.15.1
`pyscf/pbc/gto/cell.py` (`get_SI`) uses `Mole.atom_coords` from
`pyscf/gto/mole.py` to supply site phases. The pin projects each site
with a dense matrix built using NumPy 2.6.0 `outer`, then evaluates
`vdot` and contracts with `lib.PauliMatrices` from
`pyscf/lib/numpy_helper.py`. Each JSON line gives the reflection, moment
case, real and imaginary pairs for T, intensity and channel matrix.

For the example moments (`mixed`) and unit factors the reference gives

| (h,k,l) | T | I | Channels by row |
| --- | --- | --- | --- |
| (0,0,1) | (1, −i, 0) | 2 | [[0, 0], [4, 0]] |
| (0,0,−1) | (1, i, 0) | 2 | [[0, 4], [0, 0]] |
| (1,2,2) | (4/9, −10/9 − i, 8/9 + i) | 38/9 | [[145, 125], [269, 145]] / 81 |

At (1,2,2), moments $Q,-2Q$ give zero transverse intensity
($3.14\times10^{-32}$ numerically). Two equal unit x moments cancel at
(0,0,2) ($1.50\times10^{-32}$) and reinforce at (0,0,4) ($I=4$).
Tests require null intensities below $10^{-24}$ and use absolute tolerance
$10^{-12}$ with zero relative tolerance for amplitudes, intensities and
$u\cdot T$. The conjugated-phase control preserves I but fails the
(0,0,1) channel check.
