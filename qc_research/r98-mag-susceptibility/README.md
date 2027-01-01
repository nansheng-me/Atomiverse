# Static susceptibility of a spin 3/2

This CPU research example computes the isothermal response of one spin in
reduced units (ℏ = kB = μB = 1). Entry (i, j) is the derivative of the
thermal mean of moment i with respect to probe field j at zero probe field.
Rows and columns follow x, y, z. A fixed bias b along z remains in place
during differentiation. The model excludes orbital response, interactions
between spins and frequency dependence.

Run from the checkout root in Bash with the offline research environment.

```bash
source <(grep '^py=' qc_research/check.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
dir=qc_research/r98-mag-susceptibility
PYTHONPATH="$dir" "$py" -B - <<'PY'
from kubo import Kubo
from model import MOMENTS, hamiltonian

response = Kubo(hamiltonian(0.6, 0.0), MOMENTS)
print(response.susceptibility(2.0))
PY
"$py" -B "$dir/pin.py"
bash qc_research/check.sh r98-mag-susceptibility
```

The example gives χxx ≈ 4.4331636161. The pin prints one JSON line per
case with the tensor and the maximum change under field refinement.
The inputs (D, b) are (0, 0), (0.6, 0), (0.6, 0.17) and (10⁻¹², 0),
each at inverse temperatures β = 0.5, 2 and 5.

## Model and CPU sum

In the basis m = 3/2, 1/2, −1/2, −3/2, the raising operator has
superdiagonal (√3, 2, √3). The moments are M = g S with rows of g given by
(1.2, 0.3, −0.2), (0.3, 1, 0.1) and (−0.2, 0.1, 1.4). The Hamiltonian is
H(B) = H₀ − B·M with H₀ = D(Sz² − I/4) − b Mz.

Differentiating the Gibbs exponential with respect to Bj at zero gives
∫₀^β exp[−(β−s)H₀] Mj exp[−sH₀] ds. In the energy basis the integral
divided by the partition function multiplies each moment entry by
Kmn = (pm − pn)/(En − Em), where p denotes normalized Boltzmann weights.
Differentiating the normalization gives the second term in

```text
χij = Re Σmn Kmn Mi[m,n] Mj[n,m] − β ⟨Mi⟩ ⟨Mj⟩.
```

At low temperature with nonzero bias, the two terms can grow with β
even when their difference stays finite. Since Kmm = βpm, replacing
each Mi by Mi − ⟨Mi⟩I in the sum accounts for the normalization exactly.
The code centers a copy of the rotated moments for each temperature
before contracting them, avoiding this cancellation. For
x = β|En − Em| the code evaluates Kmn as
β max(pm,pn) [−expm1(−x)/x], with the bracket equal to one at x = 0.
This avoids subtracting nearly equal populations and includes **every**
equal-energy pair. Retaining only diagonal terms in the quartet gives
χxx = 0.1 at β = 2, which fails the Curie prediction of 3.925.

A CPU instance takes H₀ and three Hermitian moment matrices of shape
(3, n, n). It converts both inputs to complex double precision before
diagonalization and rotation. It raises `ArithmeticError` if an input
moment differs from its adjoint by more than 2×10⁻¹² in any entry.
It uses NumPy 2.6.0 `numpy.linalg.eigh` (in
`numpy/linalg/_linalg.py`) once, shifts energies by their minimum and
renormalizes the eigenvectors to limit roundoff in their lengths.
For A = U† Mi U it stores (A + A†)/2. This restores real diagonal
entries and conjugate off-diagonal pairs after the rotation. For each
positive β, the code averages the centered moment products for (m, n)
and (n, m) before multiplying by Kmn.
Hermiticity makes the products complex conjugates, so their imaginary
parts cancel before large thermal weights can amplify roundoff. Since
Kmn = Knm and the sum includes both directions, this preserves the sum
and counts each diagonal entry once. Setup costs O(n³), each temperature
costs O(n²) and storage is O(n²) for three components.

## Independent checks

The pin uses SciPy 1.18.1 `scipy.linalg.expm` (in
`scipy/linalg/_matfuncs.py`, Al-Mohy–Higham scaling and squaring) in the
original basis. It batches the six signed fields per step and contracts
Tr(W Mi)/Tr(W) with W = exp(−βH) in complex double precision. This costs
18 dense exponentials per case, O(n³) work and O(n²) storage.
The centered derivatives C(h) at h = 10⁻³, h/2 and h/4 yield
R(h) = [4 C(h/2) − C(h)]/3. The fourth-order truncation error decreases
with h while floating-point cancellation in the differences grows as
1/h. There is no sampling error.

The maximum change from R(h) to R(h/2) must be at most 2×10⁻⁹. All nine
raw CPU entries must match R(h/2) within 2×10⁻¹⁰. The test freezes the
fifth output tensor for D = 0.6, b = 0, β = 2. Both paths check imaginary
residuals against 2×10⁻¹² before taking real parts. CPU symmetry uses the
same absolute tolerance, as do complex doublet rotations and zero-bias
checks on the pin grid. All relative tolerances are zero.

For D = 0.6 and b = 0.17, the test at β = 2 also compares single-precision
inputs with the finite-field derivative of the same rounded matrices in
double precision. At β = 100000 the first excitation has β(E₁ − E₀) > 25000,
so thermal corrections are negligible. The test uses `scipy.linalg.eigh`
and the nondegenerate ground-state response
2 Re Σ_{n>0} ⟨0|Mi|n⟩⟨n|Mj|0⟩/(En − E₀) with absolute tolerance 2×10⁻¹².

For Δ = 2D > 0, the lower and upper populations per state are
p = 1/[2(1 + exp(−βΔ))] and q = p exp(−βΔ). Spin matrix elements give
χ = g diag(t, t, l) gᵀ. The lower doublet contributes 2βp to t and the
two transitions across the gap add 3p[1 − exp(−βΔ)]/Δ. The longitudinal
variance gives l = β(p + 9q)/2. At D = 0 the quartet obeys χ = 5βggᵀ/4.

At β = 100000 and zero bias, the tests compare the original basis,
a complex rotation within each doublet and a real rotation across the
gap against the analytic tensor for D = 10⁻¹² and 0.6. The respective
χxx values are approximately 196250.00725 and 154001.9125. At this scale
one double-precision spacing is about 3×10⁻¹¹. These comparisons use
2×10⁻¹⁰ absolute tolerance, with the same 2×10⁻¹² checks on imaginary
residuals and symmetry.

For D = 0 and weak bias b = 10⁻⁶ at β = 100000, χxx ≈ 194973.389213.
The test uses SciPy 1.18.1 `scipy.linalg.expm_frechet` with
`method="blockEnlarge"` in the original basis to obtain W = exp(−βH₀)
and its derivative dW in direction βMj.
With Z = Tr(W), the reference column is Tr[Mi (dW − W Tr(dW)/Z)]/Z.
All nine entries use the same 2×10⁻¹⁰ absolute tolerance.
