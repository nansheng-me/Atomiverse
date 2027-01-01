# Two-orbital Kanamori atom

This CPU research example computes the interaction matrix and its atomic
multiplets for two degenerate orbitals. All energies are in eV. The one-body
term, chemical potential and energy offset are zero. There is no bath or
DMFT self-consistency loop.

## Run from the worktree root

The calculation and tests use NumPy. The independent pin also requires PySCF.
Use the research environment in Bash.

```bash
source <(grep '^py=' qc_research/check.sh)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
slug=r98-dmft-kanamori
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
from kanamori import hamiltonian, sector_energies

h = hamiltonian(4.0, 0.5)
print(h[9, 6], h[3, 12])
print(sector_energies(h)[2])
PY
bash qc_research/check.sh "$slug"
"$py" -B "qc_research/$slug/pin.py"
```

Expect spin flip −0.5, pair transfer +0.5 and the six two-electron levels
2.5, 2.5, 2.5, 3.5, 3.5, 4.5. The pin emits one JSON object with versions,
basis, signed entries and sorted levels indexed by particle count for
$(U,J)=(4,0.5),(3.7,0.37),(4,0)$.

## Basis and interaction

`hamiltonian(u, j)` returns a real 16 × 16 matrix with bra and ket indexed by
occupation mask. Bits from low to high are $a↑,a↓,b↑,b↓$. Creation operators
appear in ascending order from left to right. Annihilating an occupied bit
contributes $(-1)^k$ for $k$ occupied lower bits. The transpose creates.

Each doubly occupied orbital costs $U$. Across orbitals an opposite-spin
pair costs $U'=U-2J$ and a parallel pair costs $U'-J$. With
$S_m^+=c_{m↑}^\dagger c_{m↓}$ and $P_m=c_{m↓}c_{m↑}$, the remaining terms are

$$
-J(S_a^+ S_b^- + S_b^+ S_a^-) + J(P_a^\dagger P_b + P_b^\dagger P_a).
$$

The coefficient of $U$ is the number of electron pairs $N(N-1)/2$ on
each diagonal entry. The code applies the products right to left and adds
the transpose of the combined transfer and spin-flip terms once.
It tabulates both coefficient matrices at import. For dimension $D=16$,
dense products cost $O(D^3)$ at setup. Each new interaction takes $O(D^2)$
work and space. Given a number-conserving matrix, `sector_energies(h)`
returns five sorted arrays for $N=0,1,2,3,4$. Diagonalizing the blocks costs
$O(\sum_N d_N^3)$ for $d_N=1,4,6,4,1$.

## Independent checks

The opposite-spin masks 9 and 6 have diagonal $U'$ and coupling $-J$.
Their symmetric combination joins the two parallel states in the triplet
at $U-3J$. The antisymmetric combination is a singlet at $U-J$.
The doublons 3 and 12 have diagonal $U$ and coupling $+J$, giving singlets
at $U-J$ (difference) and $U+J$ (sum). Counting pairs gives energies
$0,0,3U-5J,6U-10J$ for $N=0,1,3,4$, respectively.

The pin uses the invariant real-orbital tensor in chemists' notation

$$
(pq|rs)=(U-2J)\delta_{pq}\delta_{rs}
+J(\delta_{pr}\delta_{qs}+\delta_{ps}\delta_{qr}).
$$

It requests every determinant in each of the nine spin sectors from PySCF
2.15.1. In `fci/direct_spin1.py:159–190,208–263`, `make_hdiag` and `pspace`
use `ao2mo/addons.py:60 restore` and `fci/cistring.py:365 addrs2str`.
The direct and exchange sums and signed Slater–Condon triangle come from
`lib/mcscf/fci_contract.c:555,635–748` (`FCImake_hdiag_uhf`,
`FCIpspace_h0tril_uhf`, `FCIpspace_h0tril`). NumPy 2.6.0
`linalg/_linalg.py:1246 eigvalsh` gives eigenvalues only. For one electron
of each spin, addresses map to masks 3, 9, 6, 12. Only mask 6 needs a swap
from alpha-first order, so its row and column both change sign.

The tests check eigenstate residuals and $S^2$ (triplet 2, singlets 0 with
$\hbar=1$), Hermiticity and commutation with $N,S_z,S^+,S^-$ and the real
orbital rotation generator
$\sum_\sigma(c_{a\sigma}^\dagger c_{b\sigma}-c_{b\sigma}^\dagger c_{a\sigma})$.
Tensor products construct these generators independently. Reversing either
coupling symmetrically leaves the spectrum unchanged. The spin and orbital
commutators detect the respective errors. Absolute tolerance is $10^{-12}$
in eV for energies, entries and energy residuals, and $10^{-12}$ for spin
residuals, with zero relative tolerance.
