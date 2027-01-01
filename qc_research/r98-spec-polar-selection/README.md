# Raman polarization selection rules

Run from the checkout root in the local research environment with Bash.

```bash
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-spec-polar-selection/pin.py
bash qc_research/check.sh r98-spec-polar-selection
```

The first command after interpreter selection prints JSON keyed by direction
and model. Each amplitude and intensity pair lists parallel first and crossed
second, as exact rational strings. The scoped runner checks the independent
float64 CPU projection. These are relative intensities for real, symmetric
model tensors and linear polarizations. The example assumes the tensors are
given. It does not compute molecular polarizability derivatives, frequencies,
absolute cross sections or orientational averages.

## Changing the polarization

For a nonzero integer pair `(m,n)`, let `N = m² + n²`. The incident and
parallel polarization is `e = (m,n,0)/√N`. The crossed analyzer is
`f = (−n,m,0)/√N`. For analyzer `s`, the signed amplitude is the projection
`sᵀ R e` of the induced dipole. Only the laboratory xy block
`[[a,b],[b,d]]` contributes. Multiplying the two normalization factors
gives the exact expressions used by `pin.py` in `reference(m, n)`.

```text
A_parallel = (a m² + 2 b m n + d n²) / N
A_crossed  = (b (m² − n²) + (d − a) m n) / N
I          = A²
```

`reference` converts both direction components to Python integers with
`operator.index` before multiplying, so fixed-width NumPy integers cannot
overflow. Python's `fractions.Fraction` keeps the ratio and its square exact.
A zero numerator forbids that channel. Rotating the polarization by 45°
interchanges the allowed channels of D and S.

| Tensor | Intensity at (1,0) | Intensity at (1,1) |
| --- | --- | --- |
| 2I (twice the identity) | (4,0) | (4,0) |
| D = diag(1,−1,0) | (1,0) | (0,1) |
| S with xy = yx = 1 and all other entries zero | (0,1) | (1,0) |
| Mixed `[[2,1,1],[1,−1,−2],[1,−2,3]]` | (4,1) | (9/4,9/4) |

All four also run at (3,4). Here 2I still gives (4,0) and the mixed
amplitudes are (26/25,−43/25). Checking the sign detects a reversed crossed
analyzer even when the intensities agree.

## Changing the frame

The columns of `Q = [[2,2,1],[−1,2,−2],[−2,1,2]] / 3` give the new axes
in the original frame. For a passive change, `R′ = Qᵀ R Q` and `v′ = Qᵀ v`.
Orthogonality gives `s′ᵀ R′ e′ = sᵀ Q Qᵀ R Q Qᵀ e = sᵀ R e`. The same
laboratory pin therefore applies in the identity, Q and Qᵀ frames.
The tests check proper rotations and pin the convention with
`Qᵀ x = (2,2,1)/3` and `(Qᵀ D Q)xy = 2/3`. Transforming D alone and keeping
the x and y polarizers fixed gives crossed intensity 4/9. The regression
requires that value to fail the forbidden-zero comparison.

In `test_selection.py`, `change_frame` transforms the full batch of M tensors
and the two analyzer rows. `project` forms each dipole once and multiplies by
both analyzers together. It returns two (M,2) arrays in linear time and space
per direction and frame. The tests compare signed amplitudes and intensities
with absolute tolerance 1e−13, zero relative tolerance and no NaN matches.
This allows roundoff in the short matrix products for these order-one inputs.
Forbidden amplitudes must agree directly with zero, and allowed intensities
must exceed the tolerance.
