# Spin projection in a two-site CAS(2,2)

This CPU example separates a real two-electron state into singlet and triplet
components. It keeps all six determinants, including both parallel-spin states.
It assumes two orthonormal spatial orbitals, a common orbital basis for both
spins and ℏ = 1. The Hubbard dimer illustrates spin symmetry in model energy
units. The example covers neither larger active spaces nor spin-orbit coupling.

## Try it

From the checkout root in the offline research environment, use the interpreter
selected by the scoped runner. This example prints the two sector weights for
the determinant with α on site 0 and β on site 1.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/r98-cas-spin-adapted "$py" -B - <<'PY'
from spin_adapted import project

singlet, triplet = project([0, 0, 1, 0, 0, 0])
print(singlet @ singlet, triplet @ triplet)  # 0.5 0.5
PY
"$py" -B qc_research/r98-cas-spin-adapted/pin.py
bash qc_research/check.sh r98-cas-spin-adapted
```

## Basis and algorithm

`project(ci)` accepts real coefficients of shape `(..., 6)` in the order
`αα, 00, 01, 10, 11, ββ`. Each parallel-spin determinant occupies both sites.
In the middle block the β index varies fastest and
$|ij\rangle=a^\dagger_{i\alpha}a^\dagger_{j\beta}|0\rangle$.
The two float64 outputs retain the input shape and are unnormalized.
Divide each nonzero component by its norm to obtain a pure state.

Exchanging the two spins and restoring α-first creator order contributes a
fermionic minus sign. The spin singlet is therefore symmetric in the orbital
indices of the middle coefficient matrix $C$. Its component is $(C+C^T)/2$,
and the triplet component is $(C-C^T)/2$. Both parallel-spin determinants
belong entirely to the triplet. The projector copies 00
and 11 directly to the singlet. It halves the 01 and 10 coefficients before
taking their sum and difference if either magnitude exceeds half the float64
maximum. Otherwise it halves the results to preserve subnormal pure states.
For a batch of $B$ states the work and output storage are linear in $B$.
Projection requires no spin matrix or eigensolve. Full enumeration gives
zero sampling error, with floating-point roundoff remaining.

`hubbard(t=0.5, u=1.5)` returns the dense Hamiltonian with hopping
$h_{01}=h_{10}=-t$ and zero site energies. The function converts the real
scalar `t` to float64 before negation. This preserves the sign of $-t$ for
unsigned inputs and accepts fractions and large integers such as
`Fraction(1, 2)` and `10**20`. In the middle block each electron hops
independently, giving $h\otimes I+I\otimes h$. Repulsion $U$ contributes
only on 00 and 11. Pauli exclusion blocks hopping for parallel spins, leaving
$\mathrm{tr}(h)$. The odd double occupancy has energy $U$. The even combination
and the singly occupied singlet have matrix
$\left(\begin{smallmatrix}0&-2t\\-2t&U\end{smallmatrix}\right)$.
At the stated parameters the singlet energies are −0.5, 1.5 and 2.
All three triplets have zero energy.

## Independent check

The standalone pin prints one JSON object. In PySCF 2.15.1,
`fci/spin_op.py:184–259` (`contract_ss`) applies
$Q=S^2=M_s^2+(S_+S_-+S_-S_+)/2$ to each unit column using signed spin flips
from `fci/cistring.py`. For sectors (2,0), (1,1) and (0,2),
`fci/direct_spin1.py:208–263` (`pspace`) uses `make_hdiag` and the
Slater–Condon routines in `lib/mcscf/fci_contract.c:555–748` with only
$(iiii)=U$ nonzero among the two-electron integrals. The pin checks the
full address order and diagonalizes $Q$. Its eigenvalues are 0 and 2, each
threefold degenerate. Comparing $V_S V_S^T$ avoids choosing a particular
eigenbasis within a degenerate sector. Dense diagonalization costs cubic
work and quadratic storage in the determinant count.

For 01 the mean and variance of $Q$ are both 1. After projection and
normalization the means are 0 and 2 with zero variance. The Hamiltonian
commutes with $Q$ and each projector. Adding $(n_{0\alpha}-n_{0\beta})/8$
breaks that symmetry. The largest absolute commutator entries become 0.25
for $Q$ and 0.125 for each projector. The tests use zero relative tolerance
and absolute tolerance $10^{-12}$, dimensionless for spin and weights and
in model energy units for Hamiltonian entries, energies and commutators.
