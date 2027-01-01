# Boundary propagation on an open three-site chain

This CPU research example checks a sign-free imaginary-time Green function in
dimensionless units. Sites are numbered 0, 1, 2. Row `i` gives the initial site
and column `j` the final site. There is no direct hop between the endpoints,
yet the finite-time probability of going from 0 to 2 is **1/12**.

Run from the research checkout root with the interpreter used by the scoped
runner (Python 3.12, NumPy 2 and SciPy).

```bash
source <(grep '^py=' qc_research/check.sh)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$py" -B qc_research/r98-qmc-boundary-green/pin.py
bash qc_research/check.sh r98-qmc-boundary-green
```

## Exact reference

[The pin](pin.py) emits one JSON object with the inputs and exact rational
strings for `K`, `G`, `pi` and `F`. It checks the eigenpairs of the Hamiltonian
and their mutual orthogonality using integer dot products.

```text
H = [ 2 -1  0 ]       E    eigenvector
    [-1  1 -1 ]       0    (1,  2,  1)
    [ 0 -1  2 ]       2    (1,  0, -1)
                      3    (1, -1,  1)
```

At τ = ln 2 the spectral theorem gives
`K = exp(−τH) = Σ 2^(−E) vvᵀ/(vᵀv)`. Each term is rational, so
`spectral_pin()` uses Python's `fractions.Fraction` throughout. With
`ψ = (1, 2, 1)` and `D = diag(ψ)`, the importance-sampled matrix
`G = D⁻¹KD` has unit row sums because `Kψ = ψ`. The weights are
`π = ψ²/6 = (1/6, 2/3, 1/6)`. Symmetry of K makes the equilibrium flux
`Fᵢⱼ = πᵢGᵢⱼ = ψᵢKᵢⱼψⱼ/6` symmetric. For example, `G₀₁ = 7/12` and
`G₁₀ = 7/48` give the same flux of `7/72` in each direction.

## Independent CPU check

[The test](test_green.py) constructs the row generator from hopping rates.
Each endpoint hops inward at rate 2. The middle site hops to each neighbor
at rate 1/2. The diagonal is the negative total exit rate.

```text
Q = [-2    2    0  ]
    [ 1/2 -1    1/2]
    [ 0    2   -2  ]
```

Since `Q = −D⁻¹HD`, exponentiating `τQ` gives G. The function `cpu_green()`
uses `scipy.linalg.expm` (SciPy 1.18.1, `scipy/linalg/_matfuncs.py`) for
`B = exp(τQ/2)`. Two successive half steps give `G = B B` because the
generator is constant. Row and column scaling recover `K = DGD⁻¹`.
The dense exponential, matrix product and sum of n projectors each take
O(n³) arithmetic and O(n²) storage. Scaling and flux take O(n²) work.

A 256-site regression keeps the endpoint rates and sets the hopping rate
between interior neighbors to one. On this chain a single full step produced
negative subnormal probabilities for distant sites. Composing half steps
passed the nonnegativity and row sum checks without clipping the result.

For three sites the tests compare every entry with the exact pin in float64.
They require finite nonnegative entries, normalized rows, `πG = π` and
`max |F − Fᵀ| ≤ 1e−13`. The absolute tolerance of 1e−13 allows roundoff
on this small matrix. Relative tolerance is zero and NaNs fail.

As a negative control, add 1/1024 to each flux on the cycle 0 → 1 → 2 → 0
and subtract it on each reverse edge. Both flux marginals stay fixed.
Dividing rows by π gives a positive, normalized, stationary transition
matrix that must fail the same balance check with a defect of 1/512.

The exact pin covers only the three-site chain at τ = ln 2. This example does
not simulate walkers, estimate sampling error or address a fermion sign problem.
