# CAS retained weight and spin-chain fidelity

This CPU regression checks how much of an eight-spin ground state survives
a single cut after site 4. It passes signed coefficients from the
[R98 sector solve](../r98-cas-dmrg-truncation/schmidt.py) directly to the
[CAS Schmidt decomposition](../cas-schmidt/schmidt.py). The check covers
a singly occupied active space with four α and four β electrons. It makes
no claim about general orbital occupations or DMRG sweeps.

## Run offline

From the worktree root in Bash, print the dense reference as JSON and run
the integration tests. The module names distinguish the two Schmidt
implementations and their reference scripts.

```bash
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd qc_research && "$py" -B -m r102-cas-truncation.pin)
bash qc_research/check.sh r102-cas-truncation
```

## What the comparison measures

The open spin-½ Heisenberg chain has ℏ = 1 and successive couplings
(1, 0.7, 1, 0.7, 1, 0.7, 1) in strong-bond units. The central bond
remains in the Hamiltonian. R98 `solve()` diagonalizes the 70-dimensional
four-up sector and returns the ground vector and four normalized truncated
columns in the full 256-state basis. Read bits 7 through 0 in site order.
Each set bit becomes α (1) and each clear bit becomes β (2). For example,
`11110000` maps to `(1, 1, 1, 1, 2, 2, 2, 2)`. Keep each signed amplitude
unchanged. Packing the occupations back into bytes must recover every
ground coefficient exactly.

`schmidt(occupations, 4, RANKS)` takes the global caps 1, 4, 7 and 16.
The occupied blocks have widths 1, 4, 6, 4 and 1. Their singular values
give numerical rank 16 and discarded probabilities for all caps. The
mapping visits eight bits per configuration. One matrix-vector product
computes all four overlaps, with 256 terms each. This avoids allocating
a full eight-orbital Fock tensor.

The [independent reference](../r98-cas-dmrg-truncation/pin.py) builds
each exchange term as the swap divided by two minus one quarter of the
identity. It checks the singlet and triplet energies and solves for the
lowest two eigenpairs in all 256 states. The gap must exceed 1e-8 and
the ground residual must be at most 1e-11 in strong-bond units.

Reshape the normalized ground vector to a 16 by 16 matrix \(C\). Let
\(Q_k\) contain the leading eigenvectors of \(CC^\dagger\). Each partial
cutoff must have a density eigenvalue gap above 1e-8. For the orthogonal
projection \(Y=Q_kQ_k^\dagger C\), the reference checks that the squared
norm plus the omitted density eigenvalues sums to one. Hence

\[
|\langle C,Y/\|Y\|_F\rangle|^2
= \|Y\|_F^2 = 1 - w_k,
\]

where \(w_k\) is the discarded weight. The test compares CAS tails with
both R98 and the dense reference. It compares retained weights with the
frozen pins and the squared overlaps of the actual R98 columns. Rank 1
retains about 0.9623331 and rank 16 recovers unit fidelity. Norms,
probabilities and fidelities use absolute tolerance 1e-12, zero relative
tolerance and reject NaNs.

Swapping sites 4 and 5 only in the CAS input preserves rank 16 but changes
the cut. Exchanging the first two state columns preserves normalization
but changes the cap order. Both controls must fail the same fidelity check.
