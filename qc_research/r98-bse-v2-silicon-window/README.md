# Silicon band windows in static TDA-BSE

This CPU research check uses [frozen silicon](../fixtures/si.npz) at Γ with
real orbitals and a closed shell. It computes every singlet and triplet
excitation in Hartree (Ha) in the Tamm–Dancoff approximation. The same
orbital energies `eps` determine both the gaps and static screening. There
is no quasiparticle shift. The finite model cannot establish convergence
with respect to crystal momentum or predict a bulk optical gap.

Run from the repository root in Bash using the local research environment.

```bash
bash qc_research/check.sh r98-bse-v2-silicon-window
source <(grep '^py=' qc_research/check.sh)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$py" -B qc_research/r98-bse-v2-silicon-window/pin.py
```

The first command runs the regression without importing PySCF. The second
prints one JSON record with the input SHA-256, PySCF version, original
band labels, transition counts and sorted spectra in `roots_Ha`. The test
pins both endpoints of each spectrum from PySCF 2.15.1 and checks every
root against a separate dense spin projection.

## What changes with the window

Band indices start at zero. The upper bound is excluded. The cuts keep
near-degenerate groups together while varying the occupied and empty
spaces separately. Each calculation slices all four chemist ERI indices
and recomputes the screening with just the retained transitions.

| Window | Occupied | Empty | Roots per spin |
| --- | --- | --- | ---: |
| [0, 12) | 0–3 | 4–11 | 32 |
| [0, 8) | 0–3 | 4–7 | 16 |
| [1, 8) | 1–3 | 4–7 | 12 |
| [1, 7) | 1–3 | 4–6 | 9 |

[The fixture solver](../fixtures/bse/bse.py) uses `solve` with the empty
index varying fastest. It factors the transition metric
$\mathrm{diag}(\Delta/4)+X$ by Cholesky and shares one screened interaction
between both spin sectors. [The independent calculation](test_silicon_window.py)
enumerates the occupied index fastest and matches rows and columns by the
original $(i,a)$ labels.

For $\Delta_{ia}=\epsilon_a-\epsilon_i$, [ordered-pair screening](../fixtures/bse/iterative.py)
uses `screen` to solve $(I-VP)W=V$. The diagonal of $P$ is $-2/\Delta_{ia}$
on both $ia$ and $ai$, and zero elsewhere. For real orbitals the two
orientations give $-4/\Delta_{ia}$. With $p=(i,a)$ and $q=(j,b)$ define

$$
D_{pq}=\delta_{pq}\Delta_{ia}-W_{ij,ab},\qquad X_{pq}=V_{ia,jb}.
$$

The two spin-conserving channels have diagonal blocks $D+X$ and
off-diagonal blocks $X$. Projecting with $Q_\pm=[I,\pm I]^T/\sqrt{2}$
gives the singlet $D+2X$, the triplet $D$ and zero coupling. A rank-one
two-band case checks the dielectric factor $1+4(0.1)^2/0.5=1.08$ analytically.

[The pin](pin.py) factors $V=U\Lambda U^T=L^TL$ once per window with
$L=\sqrt{\Lambda}U^T$. It rejects eigenvalues below $-10^{-13}$ Ha, clips
only the remaining negative roundoff and checks reconstruction to
$10^{-13}$ Ha. In PySCF's `gw/bse.py`, `_get_lpq_bar` uses
$\chi=-4L_{ov}\mathrm{diag}(1/\Delta)L_{ov}^T=LPL^T$.
Consequently $L^T(I-\chi)^{-1}L$ satisfies the same Dyson equation.
`bse_full_diagonalization` with `TDA=True` uses these screened factors
and adds twice the bare exchange for the singlet alone.

For $n$ bands and $t$ transitions the dense ordered-pair solve and the
auxiliary factorization each cost $O(n^6)$ work and $O(n^4)$ storage.
Spin assembly costs $O(t^2)$, projection and diagonalization $O(t^3)$.
The fixture's reduced screening costs $O(t^3+t^2 n^2+t n^4)$.

## Checks and controls

All comparisons use zero relative tolerance. The absolute limits are
$10^{-11}$ Ha for screening, kernels, roots and eigenpair residuals and
$10^{-12}$ for dimensionless orthonormality. These allow double-precision
roundoff without comparing eigenvector directions across close roots.

Only principal submatrices with **fixed full-space screening** must
interlace the full spectrum. Recomputing screening changes the retained
matrix elements. In [1, 7), holding screening fixed or using just one
exchange term must each shift at least one singlet root by more than
$10^{-4}$ Ha relative to the correctly re-screened spectrum.
