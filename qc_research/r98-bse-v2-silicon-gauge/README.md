# Silicon orbital gauge check

This CPU example checks whether changing orbital signs or reordering bands
changes a static, real, closed-shell TDA-BSE calculation at Γ. It uses the
[Si fixture](../fixtures/si.npz) with 4 occupied and 8 virtual orbitals,
KS energies, chemist's ERIs in Hartree and no quasiparticle correction.
The 32 transitions `(i,a)` have the virtual index varying fastest.

## Offline replay

Run in Bash from the research worktree root with the prepared environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-bse-v2-silicon-gauge
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
```

The pin prints one JSON object with all sorted roots in Ha, group sizes and
dimensionless strengths. Each spin sector has 24 groups. The lowest singlet
and triplet are 0.09685750203357456 and 0.054972055905473764 Ha. The first
singlet group has strength 0.04214235454990213 and the total is
1.3496030958765686. Triplets are dark up to projection roundoff.

The input SHA-256 is
`501aa735ec2a85d148f26f700265ae2c242e7cb6c22a0290bf6eb68685704bec`.
The [finite model](../fixtures/bse/README.md) supplies no dipoles. The
synthetic spatial probe is `D[k,l] = ((k**l mod 37) − 18)/64` in e·bohr,
with one-based transition k and Cartesian exponent l = 1, 2, 3. These
strengths check covariance only. They cannot predict optical intensities
for bulk silicon or establish convergence in bands or k points.

## Independent reference

[pin.py](pin.py) uses the equations in
[TestBSE.test_full_dyson_and_spin](../fixtures/bse/test_bse.py).
For each gap Δ = εa − εi, the diagonal polarizability Π has −2/Δ on
both ia and ai and zero elsewhere. Scale the columns of the 144 × 144
ordered-pair Coulomb matrix V and solve (I − VΠ)W = V for all columns.
Identical ia and ai Coulomb columns give a combined weight of −4/Δ.

Set `A[ia,jb] = δij δab Δ − W[ij,ab]` and `X[ia,jb] = V[ia,jb]`.
With `B± = [I; ±I]/√2`, project the explicit spin matrix
`[[A+X,X],[X,A+X]]` to obtain H+ = A + 2X and H− = A. Diagonalize each
sector separately. Start a group after every adjacent gap above 1e−8 Ha.
For its eigenvector columns Cg, form `P = Cg Cgᵀ`, `Z = P B±ᵀ [D;D]`
and `Fg = (2/3) tr(Zᵀ H± Z)`. This trace preserves the energy of each
root even in a slightly split pair and is independent of the basis used
to represent the group projector.

The [test](test_gauge.py) calls the fixture's [solve](../fixtures/bse/bse.py)
directly. It reduces screening to the Cholesky factor of diag(Δ/4) + X.
For n orbitals and t transitions the screening cost is O(t³ + t²n² + tn⁴),
compared with O(n⁶) for the dense pin. The test contracts all Cartesian
components in one CᵀD product per sector and sums the individual singlet
strengths `(4/3) ωr ‖crᵀD‖²` in each group. Opposite spin amplitudes
cancel in the triplet. This uses the length convention of PySCF 2.15.1
`pyscf/tdscf/rhf.py` (`TDA.kernel`, `transition_dipole`,
`_contract_multipole`, `oscillator_strength`), with TDA amplitudes c/√2.
The numerical reference uses only NumPy and SciPy.

## Gauge and acceptance

The test runs the original data, signs alone, permutation alone and both.
The zero-based permutation maps each new orbital slot to its old index.
Signs refer to the new slots.

```text
p = [ 2, 0, 3, 1, 8,11, 6, 4, 9, 7, 5,10]
s = [-1, 1, 1,-1, 1,-1, 1,-1,-1, 1, 1,-1]
```

Gather ε and all four ERI axes using p, multiplying each integral by
the four corresponding signs. The orthogonal transition matrix has
`Q[ia,p(i)p(a)] = s[i] s[a]` and zeros elsewhere. An independent dipole
gather must give D′ = QD. Then H′ = QHQᵀ and P′ = QPQᵀ, preserving
the spectrum and grouped trace.

The tests require finite values, exact group sizes and zero relative
tolerance. Absolute tolerances are 1e−12 Ha for Hamiltonians and roots
and 1e−10 for strengths. In the combined case a negative control keeps
the same eigensystem and permutes D without signing it. At least one
singlet group must change by more than 1e−3.
