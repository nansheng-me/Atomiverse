# Bright and dark singlets at Γ

Two degenerate excitations can share oscillator strength in different ways.
This CPU example checks what stays fixed when the eigenvectors change. It
uses a finite restricted singlet Tamm–Dancoff model with supplied length-gauge
dipoles. It makes no prediction for a material or a converged k-point mesh.

Run from the worktree root with the offline environment active. The runner
selects Python 3.12 (needed for `math.sumprod`) and discovers four tests.

```bash
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-bse-bright-dark/pin.py
bash qc_research/check.sh r98-bse-bright-dark
```

## Six labeled transitions

Take orbital energies `(-6,-4,3,5,10)/16` Ha and Coulomb integrals
`(pq|rs) = δpq δrs / 16` Ha. At k = 0 the absolute empty index a = 2,3,4
runs fastest for each occupied i = 0,1. In that order the dipole rows D are
`[(2,1,-1),(1,2,0),(0,4,0),(0,0,2),(2,1,-1),(-1,1,3)]/4` bohr.

[The fixture](../fixtures/bse/bse.py) solves static screening by Cholesky
factorization in transition space. Here every (ia|pq) vanishes, so W equals
the bare interaction and exchange vanishes. The singlet matrix
`H = diag(εa − εi) − W(ij,ab) + 2(ia|jb)` is diagonal with entries
`(8,10,15,6,8,13)/16` Ha. Rows 0 and 4 span the doublet at ω = 1/2 Ha.
The nearest other roots lie 1/8 Ha below and above it.

## What the pin measures

PySCF 2.15.1 uses occupied-by-empty blocks in `pbc/tdscf/krhf.py::_unpack`.
In `tdscf/rhf.py`, `TDA.kernel` stores X = C/√2 for unit columns C.
`transition_dipole` and `_contract_multipole` contract 2X with the dipoles,
and `oscillator_strength` uses (2ω/3)|μ|² in the length gauge. Thus for
unit polarization u each root contributes a dimensionless 4ω|C†Du|².
The Cartesian mean gives the isotropic strength.

[The independent pin](pin.py) selects labels by their exact shifted gaps.
For each raw direction q it sums 4ω(Dᵢₐ·q)²/(q·q) over those labels using
rational arithmetic, without the fixture or its eigenvectors. The totals
for x, y, z, (1,1,0) and (1,0,2) are **1, 1/4, 1/4, 9/8 and 0**.
The Cartesian mean is **1/2**. The sum depends only on P = CC† since
it equals 4ω u†D†P Du. A unitary change C → CU preserves P.

## Controls and cost

[The tests](test_bright_dark.py) select both columns by energy and check
the spectrum, gaps, residuals, orthonormality and projector. They form
B = (e₀ + e₄, e₀ − e₄)/√2 via U = C†B. Equal dipoles add in the first
column and cancel in the second. The x weights change from (1,0) in B
to (0.36,0.64) under `[[3,-4],[4,3]]/5` and (0.5,0.5) under
`[[1,i],[i,1]]/√2`. All four bases must give the same five totals and
Cartesian mean. Permuting only the dipoles to occupied-fastest order
halves the x total and must fail the same comparison.

Labels are exact. Absolute tolerances are 1e-13 for energies and residuals
in Ha and for matrix identities in their respective units, and 1e-12 for
strengths. Relative tolerance is zero.

After one fixture solve, forming C†D costs O(tr) for t transitions and r
selected roots. Rotating these three-component amplitudes costs O(r²)
and projecting all m directions costs O(rm). The tests also contract the
rotated columns directly to check complex conjugation. They compute the
dense projector once for validation.
