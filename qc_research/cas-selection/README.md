# How much of an FCI state survives the first selection?

`select_weights(h, g, coefficients, occ, cutoffs)` compares integral thresholds
in Hartree on CPU with NumPy. Each threshold starts from the same closed-shell
determinant with orbitals 0 through `occ - 1` occupied in each spin. There is
one enlargement, with a unit seed and zero pruning cutoff.

Run this example in Bash from the worktree root with the research interpreter.

```bash
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/cas-selection "$py" -B - <<'PY'
import numpy as np
from selection import select_weights

h = [[-0.75, -1], [-1, 0.75]]
g = np.zeros((2,) * 4)
orbital = np.array([2, 1]) / np.sqrt(5)
c = np.outer(orbital, orbital)
for row in select_weights(h, g, c, 1, [0.25, 0.24]):
    print(row["cutoff"], row["count"], round(row["recovered"], 6))
PY
```

At 0.25 Ha only the seed passes, with weight 0.64. At 0.24 Ha all four
determinants pass and the recovered weight is one.

## Input and output

Supply finite real arrays in one orthonormal orbital basis. The caller supplies
symmetric one-body integrals `h[n,n]` and chemists' integrals `g[n,n,n,n]`
in Hartree, with the usual permutation symmetries. Symmetries are assumed.
The integer `occ` is the number of electrons per spin, from 1 through `n`.
The full-CI (FCI) table has shape $(S,S)$ with $S=\binom{n}{\mathrm{occ}}$.
Its squared norm must be one within $10^{-12}$. Rows are alpha and columns
are beta, both ordered by increasing integer mask with bit 0 for orbital 0.
The user supplies this state. The diagnostic does no eigenstate check.

For each entry in a nonempty vector of finite nonnegative `cutoffs`, in input
order, the result dictionary contains `cutoff`, sorted masks `alpha` and
`beta`, determinant `count`, and a matrix `weights` of squared coefficients
in those mask orders. For spin sets $A_\tau,B_\tau$ the fields `recovered`
and `missing` are

$$
W(\tau)=\sum_{x\in A_\tau,\ y\in B_\tau}|C_{xy}|^2,
\qquad 1-W(\tau).
$$

This is the squared norm of the projection of a fixed state. Renormalizing
each projection would erase the loss. Roundoff can make the missing weight
slightly negative at full recovery.

## Selection and cost

For $N=2\,\mathrm{occ}$, an occupied $i$ and virtual $a$, form

$$
f_{ai}=\frac{h_{ai}-\tfrac12\sum_j g_{ajji}}{N},\qquad
T_{airs}=\tfrac12(g_{airs}+\delta_{rs}f_{ai}).
$$

The other one-body term vanishes because $a\ne i$. The single score is
$s_{ai}=\max_{rs}|T_{airs}|$. An ordered double with occupied $j<i$
and virtual $b>a$ has score $\min(s_{ai}, |g_{aibj}|/2)$ because it must
pass both screens. Those orders give each double one path from this seed.
The seed has infinite score and unreachable strings have score zero.
A mask enters **strictly above** the cutoff. At zero, uncoupled strings
and higher excitations can still be absent.

The two spin lists coincide for this seed. For each cutoff, take the
full-space indices of the passing masks and gather the corresponding
rows and columns of the squared FCI table. The size of this submatrix is
the determinant count. Summing its entries in extended precision where
available gives the recovered weight.

The sweep costs $O(n^4+D+KS+\sum_\tau D_\tau)$ for $D=S^2$,
$K$ cutoffs and $D_\tau$ returned weights per cutoff. Working storage is
$O(n^4+D)$ plus the requested outputs. The full table limits this to small
active spaces. It measures neither converged adaptive CI nor an energy error.

## Offline reference and checks

`pin.py` uses PySCF 2.15.1 and NumPy 2.6.0 independently of the selector.
The CAS(4,4) model has two electrons per spin, $h=\mathrm{diag}(-2,-1,1,2)$ Ha
and $g_{pqrs}=B_{pq}B_{rs}$. The symmetric factor has zero diagonal blocks
and virtual-occupied block $[[4,2],[1,3]]/8$ in square-root Hartree.
The cutoffs are 1/4, 1/8, 3/32, 1/16, 1/32, 1/64 and 0 Ha.

PySCF's `fci/direct_spin1.py` supplies `pspace` for all 36 determinants
and `absorb_h1e` with factor 1/2. The generator scatters the lowest
`numpy.linalg.eigh` vector by the returned addresses, beta contiguous.
It requires a gap above $10^{-8}$ Ha, residual norm at most $10^{-11}$ Ha
and squared-norm error at most $10^{-12}$. Following the initial step of
`kernel_float_space` in `fci/selected_ci.py`, it uses `as_SCIvector` and
`SelectedCI.enlarge_space` (via `SCIselect_strs` in `lib/mcscf/select_ci.c`).
Only the generator reads the resulting private `_strs` masks.
`from_fci` gathers the full ground state and `math.fsum` sums its weights.

Run the scoped checks and optionally regenerate the reference to stdout.

```bash
bash qc_research/check.sh cas-selection
source <(grep '^py=' qc_research/check.sh)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$py" -B qc_research/cas-selection/pin.py
```

Compare masks and counts exactly and finite weights with absolute tolerance
$10^{-12}$ and zero relative tolerance. The eigenvector sign is arbitrary.
The two-level example provides an independent analytic test. Negative controls
check that the comparator rejects including a tied excitation and reporting
a partial projection as fully recovered.
