# Ground-state CCSD for the Hubbard dimer

This CPU research example solves the symmetric two-site model with one
electron of each spin. The hopping `t` is positive and the interaction
`U` can have either sign. Both use the same energy unit. With no site
energies or interaction shift, the Hamiltonian is

```text
H = −t Σσ (c†Lσ cRσ + c†Rσ cLσ) + U Σi ni↑ ni↓ .
```

Run from the research checkout root in the offline environment with NumPy
and PySCF available to the runner's interpreter.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
slug=r98-cc-v2-dimer-ccsd
PYTHONPATH="qc_research/$slug" "$py" -B -c 'from dimer import solve; print(solve(1.0, 4.0))'
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
```

`solve(t, interaction)` takes `interaction = U`. Its immutable result contains
dimensionless `s_alpha`, `s_beta` and `d`, total energy `energy_over_t` and
doubles residual `residual_over_t`. Multiply the last two by `t` for energy
units. The example gives zero singles, `d ≈ −0.414214`, `E/t ≈ −0.828427`
and a residual near zero. Use `project(x, d)` to evaluate a trial double at
`x = U/t` with the same result fields.

## Choosing the physical root

Order alpha before beta and use orbitals g = (L + R)/√2 and u = (L − R)/√2.
The singles have odd parity. In the even singlet space spanned by |gg⟩ and
|uu⟩, T₁ vanishes, T₂|gg⟩ = d|uu⟩ and T₂² = 0. Projecting
(1 − T₂)(H/t)(1 + T₂)|gg⟩ gives

```text
H/t = [[x/2 − 2, x/2], [x/2, x/2 + 2]]
E/t = −2 + x(1 + d)/2
R/t = x(1 − d²)/2 + 4d .
```

The root continuous through zero is `d = −x/(4 + hypot(4, x))`. This form
avoids cancellation at weak coupling. The two configurations span the
entire even space, so CCSD gives the exact lower eigenvalue
`(x − hypot(4, x))/2` in hopping units. For x > 0, `solve` evaluates it as
`−4/(x/2 + hypot(4, x)/2)`. This keeps the binding energy negative even
when rounding in `1 + d` spoils the trial energy. At x = 10¹⁰ the energy
is −4 × 10⁻¹⁰ to float64 precision. The residual still measures the
projection at the rounded amplitude and can exceed 10⁻¹² there.

The scalar calculation takes constant time and space per input. This
reduction depends on site symmetry and the two-electron sector. The
numerical tolerance below applies to the tested grid, where float64
resolves the two roots for nonzero interaction.

## Independent check

[The pin script](pin.py) emits one JSON object per input with library
versions and a `ground` record. It passes only off-diagonal hopping −t and
on-site two-electron integrals (LL|LL) = (RR|RR) = U to PySCF 2.15.1
(`pyscf/fci/direct_spin1.py`, `pspace` and `make_hdiag`). In alpha-major
order LL, LR, RL, RR, this gives h ⊗ I + I ⊗ h + diag(U, 0, 0, U).
NumPy 2.6.0 `linalg.eigh` diagonalizes all four determinants. The dense step
costs O(N³) time and O(N²) storage for N = 4.

PySCF `pyscf/fci/addons.py` function `transform_ci` rotates the eigenvector
to C = Qᵀ Csite Q with columns g and u in Q. The script checks singlet
symmetry, vanishing mixed entries and a nonzero reference overlap.
Dividing by Cgg removes the arbitrary eigenvector phase. The singles are
Cug/Cgg and Cgu/Cgg. Subtracting their product from Cuu/Cgg gives the
signed connected double, following the restricted amplitude convention
in `pyscf/cc/ccsd.py` function `energy`.

[The tests](test_dimer.py) use t = 1 and 0.7 at x = 0, ±10⁻⁶, ±1, ±4 and
±16. They compare both singles, d and E/t with the lowest state and R/t
with zero using absolute tolerance 1e−12 and zero relative tolerance.
At x = ±4 the `upper` record comes from the highest eigenvector. Its double
is −1/d and its residual also vanishes. The opposite sign and higher energy
make it fail the same ground-state comparison at both hopping scales.
