# Spin curvature from classical torques

This CPU research example tests whether two collinear spin configurations
distinguish bilinear and biquadratic exchange. It assumes unit classical spins,
isotropic pair interactions and a common laboratory frame. It does not describe
electronic response, anisotropy or noncollinear reference states.

From the worktree root with the offline environment loaded, run

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-mag-torque-curvature
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
```

The pin prints JSON indexed by model and state. The tests compare the CPU
matrices with the same analytic expansion. To inspect the mixed alternating
state directly, continue in that shell with

```bash
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
from pin import EDGES, MODELS, STATES, J
from torque_curvature import torque_curvature

coarse, fine, hessian = torque_curvature(STATES["alternating"], EDGES, J, MODELS["mixed"])
print(hessian[0, 2])  # bond 01, xx, approximately +0.75 meV/rad²
PY
```

## Model and independent pin

Count each undirected ring bond once in
\(E=-\sum_{ij}(J_{ij}d_{ij}+K_{ij}d_{ij}^2)\), where
\(d_{ij}=s_i\cdot s_j\). All couplings and energies are in meV.
Both calculations convert J and K to float64 before arithmetic. For an
aligned dimer with J = 0 and K = 64, the diagonal curvature of
\(-64\cos^2\theta\) at zero is +128 meV/rad² even for int8 inputs.

| Bond | 01 | 12 | 23 | 30 |
| --- | ---: | ---: | ---: | ---: |
| J | 1 | 0.75 | 1.25 | 0.5 |
| K, bilinear | 0 | 0 | 0 | 0 |
| K, mixed | 0.125 | −0.0625 | 0 | 0.0625 |

Set \(s_i=\sigma_i\hat z\) with signs (+,+,+,+) or (+,−,+,−).
Use rotations \(q_i=(q_{ix},q_{iy})\) in radians about the same x and y
axes at every site. Through second order,

\[
d_{ij}=\sigma_i\sigma_j(1-\|q_i-q_j\|^2/2),\qquad
\Delta E=\tfrac12\sum_{ij} w_{ij}\|q_i-q_j\|^2,\qquad
w_{ij}=\sigma_i\sigma_j J_{ij}+2K_{ij}.
\]

In site order (0x, 0y, 1x, 1y, …), the Hessian is
\((\operatorname{diag}(W\mathbf{1})-W)\otimes I_2\).
[The pin](pin.py) puts each signed weight in both directions of a dense
adjacency matrix. SciPy 1.18.1, `scipy/sparse/csgraph/_laplacian.py`,
`laplacian` and `_laplacian_dense`, uses the column sums on the diagonal
and negates the off-diagonal entries. Both normalization and symmetrization
are off. NumPy's `kron` supplies the two axes. Neither torques nor step sizes
enter this calculation. Negative curvature is allowed at a stationary state.

## Torque calculation and checks

[The CPU calculation](torque_curvature.py) uses SciPy's
`Rotation.from_rotvec` and `apply` to rotate one spin per trial. The torque
on site i is \(\tau_i=\sum_j(J_{ij}+2K_{ij}d_{ij})(s_i\times s_j)\).
At the collinear stationary point the projected negative torque derivative
gives each column. For steps 0.01 and 0.005 rad, the function returns

\[
D(h)=\frac{\tau(-h)-\tau(+h)}{2h},\quad D(h/2),\quad
H_{\rm fd}=\frac{4D(h/2)-D(h)}{3}.
\]

Only incident bonds contribute because every untouched pair stays collinear.
Batching the two moving endpoints separately gives both columns of each
bond block. Each trial accumulates equal and opposite responses into the
moving and fixed rows, including the diagonal. No symmetry or row-sum
correction is applied. For N spins and M bonds the torque work is O(N + M).
The dense outputs and the analytic pin each require O(N²) storage and work
for this simple graph, in addition to processing the bonds.

The centered difference has an O(h²) error. Extrapolation cancels that term.
Maximum absolute entry errors in meV/rad² on the four-site ring are

| Model | State | 0.01 rad | 0.005 rad | Extrapolated |
| --- | --- | ---: | ---: | ---: |
| Bilinear | Aligned | 3.33332e-5 | 8.33332e-6 | 4.17e-11 |
| Bilinear | Alternating | 3.33332e-5 | 8.33332e-6 | 4.17e-11 |
| Mixed | Aligned | 4.99994e-5 | 1.25000e-5 | 1.56e-10 |
| Mixed | Alternating | 4.16663e-5 | 1.04166e-5 | 9.37e-11 |

[The regression](test_torque_curvature.py) requires the fine error below
0.3 times the coarse error, each extrapolated entry within 5e−10, and
symmetry and both uniform rotation residuals within 1e−11, all absolute
in meV/rad². For either axis, read the weight from the negative off-site
entry. Every ring edge connects opposite signs in the alternating state,
so \(J=(w_{\rm aligned}-w_{\rm alternating})/2\) and
\(K=(w_{\rm aligned}+w_{\rm alternating})/4\). Both must agree within
5e−10 meV on every bond, including the separate zero-K check.

An aligned-only fit with \(J_{\rm eff}=J+2K\) and zero biquadratic exchange
passes the mixed aligned matrix check. Alternating the spins reverses the
bilinear contribution alone. The same check must then fail, with an absolute
01 xx discrepancy of \(4|K_{01}|=0.5\) meV/rad² in the zero-step limit
(required above 0.49).
