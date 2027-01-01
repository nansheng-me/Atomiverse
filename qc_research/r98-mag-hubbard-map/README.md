# When does superexchange describe a Hubbard dimer?

For two electrons on two identical sites with one hopping bond −t (t > 0)
and repulsion U ≥ 0 on **both** sites, the estimate 4t²/U overstates the
singlet–triplet gap by more than 5% for 0 < U/t < 8.72871560944. The 5%
criterion is a reporting choice. This isolated, zero-temperature dimer
does not establish a threshold for a lattice or an impurity coupled to a bath.

## Run on CPU

Run these commands from the checkout root in the research environment.

```bash
source <(grep '^py=' qc_research/check.sh)
d=qc_research/r98-mag-hubbard-map
PYTHONPATH="$d" "$py" -B -c 'from hubbard import exchange; print(exchange(8.0))'
"$py" -B "$d/pin.py"
bash qc_research/check.sh r98-mag-hubbard-map
```

[exchange(x)](hubbard.py) takes one finite, nonnegative ratio x = U/t.
It returns the exact gap and leading superexchange in units of t, followed
by the fractional overestimate. At x = 8 these are approximately 0.472136,
0.5 and 0.059017. At zero the last two fields are `None`. Negative and
nonfinite inputs raise `ValueError`. Outside the representable range of
binary64, a divergent estimate can overflow near zero and a vanishing
fractional error can underflow at very large x.

## Gap and truncation error

The polarized triplet cannot hop or doubly occupy a site, so E_T = 0.
The symmetric singly occupied singlet couples to the even combination
of doubly occupied states. In units of t the block is

```text
[  0  −2 ]
[ −2   x ]
```

Its lower eigenvalue is −g, where g = (E_T − E_S)/t. Hence g(x + g) = 4.
Rationalizing gives g = 8/(hypot(x, 4) + x). The implementation halves
both denominator terms and the numerator to avoid overflow, using constant
time and memory per ratio. The large-x expansion is 4/x − 16/x³ + O(x⁻⁵).
For x > 0 the fractional overestimate is

```text
(4/x)/g − 1 = (sqrt(1 + 16/x²) − 1)/2 = g/x.
```

The last expression avoids cancellation. Setting the error to ε gives
x = 2/sqrt(ε(1 + ε)). The table brackets ε = 0.05 between 8 and 9.

| U/t | Exact gap/t | 4/x | Overestimate |
|---:|---:|---:|---:|
| 0 | 2.00000000 | undefined | undefined |
| 0.25 | 1.87890244 | 16.00000000 | 751.5610% |
| 0.5 | 1.76556444 | 8.00000000 | 353.1129% |
| 1 | 1.56155281 | 4.00000000 | 156.1553% |
| 2 | 1.23606798 | 2.00000000 | 61.8034% |
| 4 | 0.82842712 | 1.00000000 | 20.7107% |
| 6 | 0.60555128 | 0.66666667 | 10.0925% |
| 8 | 0.47213595 | 0.50000000 | 5.9017% |
| 9 | 0.42442890 | 0.44444444 | 4.7159% |
| 16 | 0.24621125 | 0.25000000 | 1.5388% |
| 32 | 0.12451550 | 0.12500000 | 0.3891% |
| 64 | 0.06243908 | 0.06250000 | 0.0976% |

## Independent check

[The dense pin](pin.py) uses NumPy 2.6.0 `kron` and `linalg.eigvalsh`.
For one α and one β electron, ordered by their sites (00, 01, 10, 11),
it constructs H/t = h ⊗ I + I ⊗ h + x diag(1, 0, 0, 1). Only the two
off-diagonal elements of h are nonzero, both −1. The polarized (2, 0)
sector has energy tr(h) = 0. Its spin-lowered partner (0, 1, −1, 0)/√2
has the same energy in the larger block, leaving the unique negative
root as the ground singlet. The pin diagonalizes one 4 × 4 matrix per
ratio in a batch, with linear total work and storage.

This determinant construction corresponds to PySCF 2.15.1
`pyscf/fci/direct_spin1.py` (`kernel_ms1`, `make_hdiag`, `pspace`) with
two orbitals, hopping −1 and only (ii|ii) = x nonzero in the interaction.
The standalone pin needs only NumPy.

[The tests](test_hubbard.py) use zero relative tolerance and absolute
tolerances of 1e−12 for g and 1e−11 for the fractional error. They reject
substituting 4/x for g at x = 1. These tolerances cover deterministic
floating-point rounding in the unrounded values. The percentages measure
systematic truncation error. There is no sampling error.
