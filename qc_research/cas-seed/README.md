# A converged selected CI root can miss the ground state

This CPU example traps both electrons on an isolated orbital. The determinant
has the lowest diagonal energy and zero residual in the **full** Hamiltonian.
The other two orbitals form a dimer whose ground state lies more than 1 Ha
lower. Changing only the orbital order lets the same solver find that state.

## Reproduce the check

From the worktree root, use Bash with the local research environment
and set `TMPDIR` to the assigned scratch directory.
The pin prints one JSON line. The scoped runner should pass four tests,
including the expected rejection of the trapped energy.

```bash
set -euo pipefail
test -d "${TMPDIR:?Set TMPDIR to the assigned scratch directory}"
export PYSCF_TMPDIR="$TMPDIR" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/cas-seed/pin.py
bash qc_research/check.sh cas-seed
```

## Model and independent references

Use three real orthonormal spatial orbitals, one alpha and one beta electron,
and zero core energy. In Hartree the only nonzero inputs are
\(h_{00}=\epsilon=-1/4\), \(h_{12}=h_{21}=-t=-1\) and the chemist's
integrals \((11|11)=(22|22)=U=1\).

The occupation of orbital 0 is conserved. With both electrons there the
energy is \(2\epsilon=-0.5\) Ha. With one electron there the lowest energy
is \(\epsilon-t=-1.25\) Ha. With neither electron there, take the symmetric
combinations of the two covalent determinants and of the two doubly occupied
determinants. Hopping connects these combinations with matrix element
\(-2t\). Their block and lower eigenvalue are

\[
H_+ = \begin{pmatrix}0&-2t\\-2t&U\end{pmatrix},\qquad
E_- = (U-\sqrt{U^2+16t^2})/2.
\]

The antisymmetric combinations have energies 0 and \(U\). Thus the global
minimum is \(E_-\approx-1.56155281280883\) Ha. The analytic prediction for
the trapped energy error is \(2\epsilon-E_-\approx1.06155281280883\) Ha.

Independently, [pin.py](pin.py) uses PySCF 2.15.1
`pyscf/fci/direct_spin1.py` (`pspace`, `make_hdiag`) and
`pyscf/lib/mcscf/fci_contract.c` (`FCIpspace_h0tril`) to assemble all nine
determinants. For the full space, `pspace` returns consecutive addresses.
The pin verifies this alpha-major order with beta varying fastest before
using the matrix directly. In this basis

\[
H_{ij,kl}= h_{ik}\delta_{jl}+\delta_{ik}h_{jl}+(ik|jl).
\]

NumPy 2.6.0 `numpy.linalg.eigh` diagonalizes the symmetric matrix. For
\(D\) determinants this reference uses \(O(D^2)\) storage and \(O(D^3)\)
diagonalization work. The analytic check needs only the sector minima.

## Selection and controls

In [test_cas_seed.py](test_cas_seed.py), `selected_root(h, eri)` returns
the energy in Ha, selected spin-space shape and full coefficient vector.
PySCF's `pyscf/fci/selected_ci.py` (`kernel_float_space`, `enlarge_space`,
`to_fci`) starts from bit mask 1 for each spin. We request one root with
energy tolerance 1e-12 Ha and both selection cutoffs zero. After folding the one-body
terms into the integrals, `SCIselect_strs` in `pyscf/lib/mcscf/select_ci.c`
requires a pair maximum times a row or column norm **strictly above** the
cutoff. Every substitution from orbital 0 scores zero. Same-spin doubles
are impossible, so the Davidson solve stays in a 1 × 1 space.

The negative control requires the ground-energy assertion to fail for
this converged, unit-weight seed. The positive control permutes every
integral axis by `[1, 2, 0]`. The dense minimum is unchanged and the
selected 2 × 2 dimer space recovers it.

A further check extends the dimer to a five-site open chain and places
the isolated orbital last. For coefficients `C`, the Hamiltonian acts as
`h @ C + C @ h` plus `U * C[i, i]` on each chain diagonal. This checks
the full residual independently of Davidson convergence. PySCF
`pyscf/lib/linalg_helper.py` (`davidson1`) defaults to the square root
of the energy tolerance for residuals. We request 1e-10 Ha explicitly
and set the squared-norm threshold `lindep` to 1e-20 so that smaller
corrections remain available until the residual meets the target.

All comparisons use zero relative tolerance. Dense energies and residuals
must agree with the analytic energy and zero within 1e-12 Ha. Selected
energies, the energy gap and full residual norms use 1e-10 Ha. Norms and
seed weight use 1e-12. This synthetic fixed-sector example tests seed
dependence only. It makes no claim about molecular calculations, production
backends or the general reliability of orbital reordering.
