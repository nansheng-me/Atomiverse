# Retarded singlet TDA polarizability

Run this CPU research check from the checkout root in the prepared offline environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-bse-v2-resolvent/pin.py
bash qc_research/check.sh r98-bse-v2-resolvent
```

The [pin](pin.py) prints one JSON record. Read each entry in `response_au` as
a [real, imaginary] pair in the order of `omega_Ha`. At 0.50 Ha the total is
approximately 4.676623004094 + 15.371899607300i a.u. The [tests](test_resolvent.py)
compare the resonant branch R, antiresonant branch A and total α separately.

## Finite model

Take one occupied orbital and energies (−0.30, 0.14, 0.26) Ha. Set
(pq|rs) = Ypq Yrs with only Y01 = Y10 = 0.2 and Y02 = Y20 = 0.1 in √Ha
nonzero. In the [BSE fixture](../fixtures/bse/bse.py) function `solve`,
Y00 = 0 makes the screened direct block vanish. Adding twice the bare
exchange to the gaps gives H below. D contains synthetic spin-adapted
length dipoles, with Cartesian components in columns.

```text
H (Ha) = [0.52  0.04]     D (e bohr) = [1.0   0.50  0.00]
         [0.04  0.58]                  [0.5  -0.25  0.75]
```

For the time dependence exp(−iωt), use z = ω + iη with η = 0.02 Ha.
The pin uses NumPy 2.6.0 `linalg.solve` (complex pivoted LU) with three
right-hand sides per shift. It solves (H − zI)Xr = D and (H + zI)Xa = D,
then takes R = tr(DᵀXr)/3, A = tr(DᵀXa)/3 and α = R + A. Both poles
±E − iη lie below the real axis. A supplies the negative-frequency partner
of each Tamm–Dancoff pole. This real, spin-restricted example omits the
full BSE coupling block and makes no material prediction.

## Independent checks

`Spectrum(H, D).response(omega, eta)` takes a NumPy frequency vector and
returns (R, A, α). NumPy `linalg.eigh` gives all columns of U in
H = U diag(E) Uᵀ. Substitution gives R and A as sums of w/(E ∓ z) with
w = ‖(UᵀD)ₛ‖²/3. Truncating roots would lose spectral weight. For n
transitions and m frequencies, diagonalization costs O(n³) once and the
broadcast sums cost O(mn), compared with O(mn³) for the independent solves.

The normalized columns (−2, 1)/√5 and (1, 2)/√5 give E = (0.50, 0.60) Ha,
w = (7/24, 5/12) in e² bohr² and dimensionless strengths f = 2Ew =
(7/24, 1/2). This uses the length-gauge 2/3 factor in PySCF 2.15.1
`pyscf/tdscf/rhf.py` (`TDA.kernel`, `_contract_multipole`,
`transition_dipole`, `oscillator_strength`). D already includes the
singlet spin factor. No molecular calculation is required.

The absolute tolerance is 10⁻¹² a.u. with zero relative tolerance at
0 and ±(0.50, 0.55, 0.60, 1.00) Ha. Checks include a unit-weight single
pole, α(−ω) = α(ω)*, real α(0), and positive Im α for ω > 0.
Reversing only the damping in A must fail the comparison and produce
|Im α(0)| > 0.09 a.u.

For stable tails, combine each pair of Lorentzians before integrating.

```text
Im α = Σ 4w E ω η / [((E − ω)² + η²)((E + ω)² + η²)]
F = 2ω Im α / π
```

The following integrals run from zero to infinity. Pairing the two
Lorentzians gives the strength and area. The static dispersion relation
gives the inverse moment at the same finite damping.

| Integral | Analytic reference | Unit |
| --- | --- | --- |
| ∫ F dω | 2 tr(DᵀHD)/3 = 19/24 | dimensionless |
| ∫ F/ω² dω | Re α(0) = 2 tr[Dᵀ(H² + η²I)⁻¹HD]/3 | e² bohr²/Ha |
| ∫ Im α dω/π | (2/π) Σ w atan(E/η) | e² bohr² |

SciPy 1.18.1 `integrate.quad` uses the infinite-interval routine with
`epsabs=epsrel=1e-12` and `limit=150`. Each result and error estimate
must be finite, with estimated and actual absolute errors below 10⁻¹⁰
in the indicated units. Integration warnings fail the check.
