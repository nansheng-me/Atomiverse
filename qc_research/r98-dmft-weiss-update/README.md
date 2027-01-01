# Matrix Weiss and Dyson updates

Run this CPU example from the checkout root in Bash with the research environment.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-dmft-weiss-update/pin.py
bash qc_research/check.sh r98-dmft-weiss-update
```

The pin prints one JSON record. Each complex scalar is a pair of real and
imaginary parts. The six tests check one update in each direction, the reference
replay, two inverse identities and a deliberately reversed matrix product.
This finite orthonormal model has a prescribed self-energy. It covers neither
an interacting impurity solver nor a DMFT convergence loop.

## Independent reference

Use eV for energies and couplings. At inverse temperature β = 8 eV⁻¹ set
z = 0.1 eV + iπ(2n + 1)/β for n = 0, 1, 2, 3. The impurity Hamiltonian h has
diagonal (0.2, −0.3) and upper off-diagonal 0.12 + 0.08i. Couple it to a bath
level b = 0.55 through v = (0.35, 0.16 − 0.11i)ᵀ and to an auxiliary level
a = −0.45 through u = (0.18 + 0.09i, −0.28)ᵀ.

```text
     [ h   v ]         [ h   v   u ]
H₀ = [ v†  b ]    H₁ = [ v†  b   0 ]
                       [ u†  0   a ]
```

[The pin](pin.py) checks Hermiticity and takes the leading 2×2 block **after**
inverting each full zI − H. H₀ supplies G₀ and H₁ supplies G. The
[tests](test_weiss_update.py) freeze both blocks from NumPy 2.6.0
(`numpy/linalg/_linalg.py`, `inv`) and feed each solve its own reference input.
This extends the [auxiliary-level construction](../fixtures/dmft/README.md)
to a complex matrix pole. The fixture's [local_matrix](../fixtures/dmft/dmft.py)
uses the full correlated space. Taking the impurity block of the full inverse
Green’s function would omit the bath hybridization term.

## Update and checks

Eliminating the independent bath and auxiliary rows by Schur complements gives

```text
G₀⁻¹ = zI − h − vv†/(z − b)
Σ    = uu†/(z − a)
G⁻¹  = G₀⁻¹ − Σ
```

Multiplying G₀⁻¹ = G⁻¹ + Σ on the left by G and on the right by G₀ gives
(I + GΣ)G₀ = G. The reverse operation gives (I − G₀Σ)G = G₀.
`weiss_update(g, sigma)` and `dyson_update(g0, sigma)` take complex128
arrays of shape (frequency, orbital, orbital) and return propagators in eV⁻¹.
Each uses one matrix product and one `numpy.linalg.solve` with all columns as
right-hand sides per frequency. For F frequencies and m orbitals this costs
O(Fm³) work and O(Fm²) storage. The dense reference uses m + 1 and m + 2
orbitals instead.

On this grid the largest 2-norm condition number across the shifted clusters,
propagators and update systems is below 2.34. Check every complex entry for
finite values and use zero relative tolerance with absolute bounds of
10⁻¹² eV⁻¹ for G₀ and G and 10⁻¹² eV for G⁻¹ + Σ and G₀⁻¹ − G⁻¹.
The largest entry magnitude of G₀Σ − ΣG₀ must exceed 10⁻⁴. Keeping G₀ on
the right while solving (I − ΣG₀)X = G₀ must give a maximum entry error
above 10⁻⁶ eV⁻¹ against G.
