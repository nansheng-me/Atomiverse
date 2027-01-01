# Bright and dark states in a degenerate singlet space

This CPU example checks what survives a change of eigenvectors at a repeated
energy. Individual lines can change from bright to dark. The total dipole
weight at that energy and the broadened spectrum stay fixed.

From the worktree root in the offline research environment, run

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-bse-v2-dark-subspace/pin.py
bash qc_research/check.sh r98-bse-v2-dark-subspace
```

The pin prints one JSON record with the input matrix, dipole, poles,
weights, both reference spectra and their maximum absolute difference.
Rows index half-widths and columns index frequencies.

## Four transitions

Use the finite, closed-shell, real-orbital Γ-point static TDA model of
[the BSE fixture](../fixtures/bse/README.md). One occupied orbital at zero
and four virtuals at 1/2 Ha give four equal gaps. In atomic units set
`(ij|kl) = Yij Ykl`, with only `Y0a = Ya0 = 1/4` nonzero for virtual a.
The rank-one construction follows [test_scalar](../fixtures/bse/test_bse.py#L13).
[solve](../fixtures/bse/bse.py#L18) factors the transition metric
`diag(gap/4) + K` by Cholesky, where `K = J/16` and J is all ones.
The 00 pair has zero coupling, so the screened direct block W(00,ab)
vanishes. The singlet Hamiltonian is `H = diag(gap) − W + 2K = I/2 + J/8` Ha.

With `q = (1,1,1,1)/2`, the projectors are `Q = qq†` at 1 Ha and
`P = I − Q` at 1/2 Ha. Take one Cartesian transition dipole
`d = (1,0,0,0)` in atomic units. In the lower space choose the columns

- `Pd / √(3/4)`
- `(0,1,−1,0) / √2`
- `(0,1,1,−2) / √6`

Right multiplication by the normalized three-point Fourier matrix U
changes the column weights from (3/4, 0, 0) to (1/4, 1/4, 1/4).
Since `(BU)(BU)† = BB†`, each energy retains its weight
`S_E = ‖B_E† d‖²`. The lower and upper weights are 3/4 and 1/4.

## Independent spectrum and regression

[The pin](pin.py) builds H directly and solves `(zI − H)x = d` with
NumPy's batched complex linear solve at `z = ω + iη`, without using the
fixture or any eigenvectors. It compares `−Im(d†x)/π` to the imaginary
part with the same sign and normalization of `(3/4)/(z−1/2) + (1/4)/(z−1)`.
[The tests](test_dark_subspace.py) use the fixture's eigenvectors,
the aligned basis and the Fourier basis to compute

```text
A(ω, η) = Σ_E S_E η / (π ((ω − E)² + η²)).
```

Each Lorentzian integrates to one over the real line, giving total area
1 in squared atomic dipole units. The grid samples ω = j/32 Ha for
j = 9 through 40 at positive half-widths η = 1/32 and 1/8 Ha.
Retaining just one mixed lower column loses weight 1/2 and lowers
A(1/2, 1/32) by 16/π. The spectral comparison must reject this case.

Dimensionless length-gauge oscillator strengths `f_E = (2/3) E S_E`
are 1/4 and 1/6, totaling 5/12. Only S enters A. The convention follows
PySCF 2.15.1, `pyscf.tdscf.rhf.oscillator_strength`. Its restricted
multipole contraction includes a spin factor and requires real amplitudes.
Here d is already specified in transition space. Complex mixing tests basis
invariance within the finite model. It gives no bulk absorption prediction.

For n transitions and m shifts, dense diagonalization and explicit
projector checks cost O(n³). Dipole contractions cost O(n²) and summing
k distinct poles costs O(mk). The independent dense solves cost O(mn³)
and store O(mn²) entries in a batch. Real inputs use float64, complex
rotations and shifts use complex128. All comparisons require finite values
and zero relative tolerance. Absolute tolerances are 1e−13 for energies
in Ha, projector entries and strengths in their respective units, and
1e−12 squared atomic dipole units per Ha for spectra.
