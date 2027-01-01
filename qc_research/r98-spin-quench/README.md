# Néel quench in an open XX chain

This CPU research example follows a spin-1/2 chain from a product state with
sites 0, 2, …, 10 up. It checks all 12 occupations, the staggered imbalance
and all 11 signed bond currents at times 0, 0.125, 0.5, 1 and 1.5 in inverse
exchange units. The convention is $J=1$, $\hbar=1$.

Run from the worktree root in Bash with the local research interpreter
(Python 3.12.3, NumPy 2.6.0 and SciPy 1.18.1).

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-spin-quench/pin.py
bash qc_research/check.sh r98-spin-quench
PYTHONPATH=qc_research/r98-spin-quench "$py" -B - <<'PY'
from quench import XXChain

result = XXChain().trajectory([0, 0.125, 0.5, 1, 1.5], m=32)
print(result["current"][1, 0])  # about +0.0621751, flowing from site 0 to 1
print(result["imbalance"])      # starts at +1, ends near -0.199224
PY
```

The pin prints one JSON record with the input, library versions and reference
arrays. The CPU method converts a nonempty sequence of real times to
`float64` before propagation, including times supplied as NumPy `longdouble`.
The result uses time as the first index, then site for `occupation` or left
site for `current`. The other entries are vectors indexed by time.

## Many-spin evolution

With $n_i=S_i^z+1/2$, the Hamiltonian is

$$
H=J\sum_{i=0}^{L-2}(S_i^xS_{i+1}^x+S_i^yS_{i+1}^y)
=\frac{J}{2}\sum_{i=0}^{L-2}(S_i^+S_{i+1}^-+S_i^-S_{i+1}^+).
$$

Each term exchanges opposite spins. In [quench.py](quench.py), bit $i$
denotes an up spin when set. The half-filled basis has $D=\binom{L}{L/2}$
states (924 here). For each bond, pair each $10$ with its $01$ partner
by flipping the two bits, in left-to-right site order. Adding the transpose
of the directed hopping matrix gives a real symmetric CSR matrix.

For each time, one Hermitian Lanczos cycle approximates
$e^{-itH}\psi_0$ by $V_m e^{-itT_m} e_1$, where $T_m=V_m^T H V_m$.
SciPy's `sparse.linalg.funm_multiply_krylov` keeps the basis real by
applying `linalg.expm` to the complex projected argument. When $m\ge D$
the full matrix exponential suffices. This avoids the loss of the final
basis vector at exact Lanczos breakdown in the two-state dimer with
SciPy 1.18.1. Both 12-site runs use sparse Lanczos.

The occupations are the sums of raw squared amplitudes with bit $i$ set.
The imbalance and rightward currents are

$$
I=L^{-1}\sum_i(-1)^i(2\langle n_i\rangle-1),\qquad
j_i=J\,\mathrm{Im}\sum_s\psi_{10,s}\psi_{01,s}^*,
$$

where $s$ fixes all other spins. In particular $\dot n_0=-j_0$.
No state is renormalized.

## Independent pin and uncertainty

Adjacent Jordan–Wigner strings cancel, leaving a one-particle matrix $h$
with zero diagonal and hopping $J/2$. [pin.py](pin.py) calls
`scipy.linalg.eigh_tridiagonal` once per chain. For $h=Q\,\mathrm{diag}(\epsilon)Q^T$,
the initially occupied even-site orbitals evolve to
$B=Q\,\mathrm{diag}(e^{-it\epsilon})Q_{\mathrm{even},:}^T$.
The Slater determinant gives $C=BB^\dagger$ with
$C_{ij}=\langle c_j^\dagger c_i\rangle$. Thus the site occupations are
$C_{ii}$ and the currents are $J\,\mathrm{Im}\,C_{i,i+1}$.

The open-chain spectrum $J\cos(\pi k/(L+1))$, $k=1,\ldots,L$, and the
Hermiticity, idempotency, trace $L/2$ and zero $\mathrm{tr}(hC)$ of the
projector are checked to absolute $10^{-12}$. An up-down dimer gives
$n_0=\cos^2(Jt/2)$ and $j_0=J\sin(Jt)/2$, fixing the sign and scale.

[The regression](test_quench.py) uses zero relative tolerance throughout.
These maxima cover the five times and are rounded up to three significant digits.

| Absolute discrepancy | Occupation | Imbalance | Current |
| --- | ---: | ---: | ---: |
| Either Krylov dimension versus the pin | 1.23e-15 | 6.67e-16 | 4.45e-16 |
| Change from 26 to 32 vectors | 0 | 0 | 2.78e-17 |

Both comparisons must stay within 1e-10. Reversing only time at 0.125
preserves occupations but changes the first current by about 0.12435.
The test requires the forward current comparison to fail.

Conservation is checked separately to 1e-11. The maximum absolute drift
was below 4.5e-15 across norm squared (1), total occupation (6), energy (0)
and `energy_squared`, the second moment $\|H\psi\|^2=11J^2/4$.
The 11 initial flips are mutually orthogonal. There is no sampling error.
Refinement measures sensitivity to truncation over this time window only.

## Reproducing the numerical methods

The SciPy 1.18.1 sources below are relative to its installed package.

- `linalg/_decomp.py` implements `eigh_tridiagonal` using LAPACK STEVD for all eigenvectors.
- `sparse/linalg/_funm_multiply_krylov.py` implements `funm_multiply_krylov` and the Hermitian three-term recurrence in `_funm_multiply_krylov_lanczos`.
- `linalg/_matfuncs.py` implements `expm` with variable-order Padé scaling and squaring.

## Scope and cost

The chain must have positive even length. This is a finite open-chain
calculation with no interactions beyond XX exchange. Longer times and
larger systems require a new convergence check. With $T$ times, the sparse
path stores $O(D(L+m+T)+m^2)$ numbers and takes $O(mDL+m^3)$ work per
time after setup. The full-space exponential costs $O(D^3)$ per time and
$O(D^2)$ matrix storage. The independent orbital calculation uses
$O(L^3)$ work per time and $O(TL^2)$ storage. The spin basis grows
exponentially, which limits this comparison to small chains.
