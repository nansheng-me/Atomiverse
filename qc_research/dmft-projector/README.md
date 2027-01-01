# Si bond projections on CPU

Given occupied plane-wave columns, `project` returns the raw trial overlap,
its singular values, the polar gauge and the orthonormal bond orbitals.
Run the example and the regression from the worktree root in Bash with the
offline research environment.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH=qc_research/dmft-projector "$py" -B - <<'PY'
from pin import silicon
from projector import SI_CENTERS, project, weakest_overlap

def projections():
    for k, q, c in silicon():
        result = project(q, c, SI_CENTERS, k=k)
        print(k, result.singular_values)
        yield k, result

print("Weakest (k, s_min)", weakest_overlap(projections()))
PY
bash qc_research/check.sh dmft-projector
```

The example gives a minimum near 0.77414. Three symmetry-related points
with two half coordinates tie within roundoff. The reported label is the
first numerical minimum in the supplied order.

## Projection convention

Pass real Cartesian `q` of shape (g, 3) in inverse bohr, including k already,
and finite occupied coefficients C of shape (g, m) in the same row order.
Give one real center per column in bohr, shape (m, 3). The label k identifies
the point in diagnostics. The silicon centers in
[the projection script](../fixtures/project.py) are a/(8b) times (+++),
(+−−), (−+−), (−−+), with a = 5.43 Å and b = 0.529177210903 Å/bohr.

For a real-space Gaussian exponent of 1 Å⁻², set α = b² in bohr⁻².
All centers share the same Gaussian envelope because the phases have unit
modulus. With d_g = |q_g|²/(4α), evaluate exp(min(d) − d_g) before
dividing by the Euclidean norm. The common scale cancels in each column.
Shifting before exponentiation preserves relative weights even when the
unscaled coefficients are subnormal. If every unscaled coefficient
underflows to zero, the projection raises `ValueError`.

```text
D_gj = exp(−i q_g·R_j − |q_g|²/(4α))
T_gj = D_gj / ‖D_:j‖₂
A = C†T = U diag(s) V†
Q = U V†
W = C Q
```

[projector.py](projector.py) returns these as `overlap`, `singular_values`
(descending), `gauge` and `orbitals`, respectively for A, s, Q and W.
It uses double precision and raises `ValueError` for invalid shapes, nonfinite
inputs, zero trial norms or max|C†C − I| ≥ 10⁻⁸. A minimum s ≤ 0.01
raises with its value and k before forming Q. The trials can overlap each
other, so singular values above one are possible. At each k the matrix
products and one reduced SVD cost O(g m² + m³) work and O(g m + m²)
storage. Streaming permits a different g at each point.

## Independent regression

The original mesh wavefunctions are absent. [pin.py](pin.py) generates a
small empirical diamond Si example. It uses the symmetric form factors
of M. L. Cohen and T. K. Bergstresser, Phys. Rev. **141**, 789 (1966),
doi:10.1103/PhysRev.141.789. The fcc primitive translations are permutations
of (0, a/2, a/2). The sites are 0 and τ = a(1,1,1)/4. In atomic units,
take fractional primitive reciprocal k components 0 and 1/2 and retain
|k+G|² ≤ 6 Ry. For Δ = G − G′ and integer n = |Δ|²/(2π/a)², use

```text
H_GG′ = δ_GG′ |k+G|² + V(n) [1 + exp(−i Δ·τ)]/2
V(3) = −0.21 Ry, V(8) = 0.04 Ry, V(11) = 0.08 Ry, zero elsewhere.
```

SciPy's `eigh` supplies the lowest five eigenpairs. Require a separation
above 10⁻⁸ Ry between the fourth and fifth, then retain four occupied
columns. Only q and C are shared with the projection. The oracle derives
the centers from the nearest translated neighbors. It uses PySCF
`gto.ft_ao.ft_ao` for four single s primitives, with H labels only as
basis carriers, then normalizes each column. It forms the dense projector
P = CC† and X = PT. Since C†C = I, X = CA and B = X†X = A†A.
Descending square roots from SciPy's `eigvalsh(B)` give s. After checking
the smallest eigenvalue exceeds 0.01², PySCF `lo.orth.vec_lowdin(X)` gives
X B⁻¹ᐟ² = C U V†. Multiplying by C† recovers Q in the same occupied basis.

To regenerate the independent pins explicitly, use the environment exports
and interpreter assignment above, then run

```bash
"$py" -B qc_research/dmft-projector/pin.py > qc_research/dmft-projector/pins.jsonl
```

[pins.jsonl](pins.jsonl) starts with model settings, versions and the global
minimum. Each following row holds k, plane-wave count g, s and B as
[real, imaginary] pairs. [The tests](test_projector.py) read these pins
and compare s, its minimum and A†A at absolute tolerance 10⁻¹⁰. They check
W and Q against the live dense reference at 10⁻¹⁰ and both orthonormality
errors at 10⁻¹¹. A complex rotation of C must preserve s and W at 10⁻¹⁰.
All numerical comparisons require finite values and zero relative tolerance.
Duplicating a center must trigger the rank check. Substituting the all-ones
spectrum of Q must fail the same pin comparison. A two-row test uses
d = (740, 740 + log(n)) and C = (0, 1)ᵀ. The overlap 1/√(n² + 1) must
match within 10⁻¹⁴ in the rejection message for n = 101 and in the
returned spectrum for n = 99.

The separate [archive](../fixtures/projected.npz) check verifies all eight
gauges at 10⁻¹⁰ and reconstructs the stored Hamiltonians with
[wannier_h](../fixtures/dmft/dmft.py) at 10⁻¹⁰ eV after converting Hartree
to Ry. A gauge alone loses the raw spectrum because Q times any positive
definite matrix has polar factor Q. The empirical example cannot reproduce
the missing mesh from the archive. This CPU check covers the occupied-space
projection only. It makes no claim about converged material bands, localization
across k, self-consistency or a DMFT impurity solution.
