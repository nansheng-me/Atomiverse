# Electron–hole products under a memory budget

This CPU simulation applies a static, real, closed-shell Γ-point Tamm–Dancoff
BSE kernel to one or more trial columns. It models device buffer capacity.
It runs no GPU code and measures neither device memory nor transfer costs.

## Run offline

From the worktree root, use the interpreter selected by the research runner.
The example uses NumPy 2.1 or later for the no-copy reshape.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH="$PWD/qc_research" "$py" -B qc_research/gpu-bse-block/pin.py
bash qc_research/check.sh gpu-bse-block
```

The pin prints four JSON Lines records covering both spins of a rank-one
model and [silicon](../fixtures/si.npz). To apply the kernel to silicon with
a 2,408-byte budget, continue in the same shell.

```bash
PYTHONPATH="$PWD/qc_research:$PWD/qc_research/gpu-bse-block" "$py" -B - <<'PY'
import numpy as np
from fixtures.bse.bse import solve
from tiling import apply, tile_size

with np.load("qc_research/fixtures/si.npz", allow_pickle=False) as data:
    eps, eri, m = data["eps"], data["eri"], int(data["nocc"])
w = solve(eps, eri, m)["w"]  # setup only
x = np.random.default_rng(505).standard_normal((m * (eps.size - m), 4))
y = apply(eps, eri, w, m, x, "singlet", 2408)
print(tile_size(*x.shape, 2408), y.shape)  # 5 (32, 4)
PY
```

## Inputs and observable

Supply finite FP64 NumPy arrays without masked entries.
The original KS energies `eps[n]` in Ha
have the `m = nocc` occupied orbitals first, below all `v = n - m` empty
orbitals. Both `eri` (bare V) and `w` (precomputed static W) are real
chemist's integrals in Ha, each of shape `(n,n,n,n)`. The caller supplies
consistent symmetric tensors. The action does not recompute screening or
check tensor symmetry. For `N = m v`, `x[N,k]` holds dimensionless columns,
including the single-vector case `k = 1`. The result has the same shape in Ha.

With zero-based indices, set $p=iv+(a-m)$ and $q=jv+(b-m)$. The virtual
index changes fastest. For `spin="triplet"` or `"singlet"`, respectively,

$$
H^t_{pq}=\delta_{pq}(\epsilon_a-\epsilon_i)-W_{ijab},
\qquad H^s_{pq}=H^t_{pq}+2V_{iajb}.
$$

[The dense fixture](../fixtures/bse/bse.py) uses a transition-space
Cholesky solve for static screening and returns both matrices. [The pin](pin.py)
multiplies each matrix by the complete trial batch. [The tests](test_tiling.py)
compare every finite component at zero relative tolerance and absolute
tolerance $10^{-12}$ Ha. For [the scalar model](../fixtures/bse/test_bse.py)
with $x=1$, the triplet is $0.5-0.06/1.08$ Ha and the singlet adds $0.02$ Ha,
checked to $10^{-13}$ Ha. Omitting the last partial column panel annihilates
the last basis vector's action. The negative control requires that same
numerical comparison to reject the corrupted result.

## Schedule and byte accounting

[The simulation](tiling.py) selects the largest integer $1\le t\le N$ satisfying

$$
8(2Nk+t^2+tk)\le B.
$$

The four owning buffers are a copy of X, zero-initialized Y, one square
kernel tile and one product panel. A budget below $8(2Nk+1+k)$ bytes raises
`ValueError` before buffer allocation. The cap excludes caller-owned host
inputs, screening, validation, Python and array metadata, and internal
NumPy/BLAS workspace. The two host tensors still need $O(n^4)$ space.

For each clipped row panel $I$, accumulate $Y_I=\sum_J H_{IJ} X_J$.
The column panels partition all transitions, so each pair contributes once,
including one gap per diagonal entry. Unlike the [occupied-row operator](../fixtures/bse/iterative.py),
both axes are clipped. Splitting each panel at virtual runs lets strided
views fill the tile in place. One matrix multiply uses all $k$ columns.
The tile can span all transitions when the budget permits. There is no
separate dense Hamiltonian. After the $O(n^4)$ input checks the action
takes $O(N^2 k)$ work. This finite-band calculation does not cover complex
orbitals, multiple k points, dynamical screening or excitation energies.
