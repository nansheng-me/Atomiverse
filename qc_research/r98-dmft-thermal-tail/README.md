# Thermal spin sum rule for the Hubbard atom

This CPU research example checks how the static bosonic mode carries the
entire local spin fluctuation. Run from the checkout root with the research
environment available.

```bash
slug=r98-dmft-thermal-tail
source <(grep '^py=' qc_research/check.sh)
PYTHONPATH="qc_research/$slug" "$py" -B - <<'PY'
from thermal_tail import spin_response

chi, total, moment2 = spin_response(2.0, [1.0, 64.0], 17)
print(chi[:, 0].real, total.real, moment2)
PY
"$py" -B "qc_research/$slug/pin.py"
bash qc_research/check.sh "$slug"
```

Each row of `chi` gives the complex susceptibility in eV⁻¹ for one β in
input order. Columns follow FFT order (0, 1, …, 8, −8, …, −1 for 17 points).
`total` is the sum of those columns divided by β. Both `total` and the squared
moment `moment2` are dimensionless. At β = 64 eV⁻¹ in the example, the static
susceptibility rounds to 16 eV⁻¹, the sum to 1/4 and the squared moment to 1.

## Model and transform

Use the empty-bath limit of [anderson_ed](../fixtures/dmft/dmft.py#L75-L104)
at zero field and half filling, with k_B = ℏ = 1. The grand canonical
Hamiltonian is H = U(n↑ − 1/2)(n↓ − 1/2), with U ≥ 0 in eV and β > 0 in
eV⁻¹. Empty and double occupations have energy U/4. Each of the two single
occupations has energy −U/4 and carries S_z = (n↑ − n↓)/2 = ±1/2.
After shifting by the lowest energy, the total probability of single
occupation is

    m² = ⟨(n↑ − n↓)²⟩ = 1 / (1 + exp(−βU/2)).

Spin symmetry gives ⟨S_z⟩ = 0. Since H commutes with S_z, the connected
correlator is constant, C(τ) = V = ⟨S_z²⟩ − ⟨S_z⟩² = m²/4. Integrating it
against exp(iν_n τ) on [0, β] gives

    ν_n = 2πn/β
    χzz(iν_n) = β V δ_{n,0}
    Σ_n χzz(iν_n) / β = χzz(0) / β = V.

The degenerate states contribute at zero frequency even for U = 0. All
omitted modes vanish exactly. Using n↑ − n↓ as the spin multiplies χzz by
four. A hybridizing bath can break local spin conservation and would need
a separate tail analysis.

For B temperatures and N positive integer time samples, the CPU routine
stores C(jβ/N) for j = 0, …, N−1 in contiguous float64 rows. NumPy's
`fft.ifft` uses the positive exponent and includes 1/N, so each complex128
row already gives χzz/β. Summing each row before multiplying it by β counts
every signed mode once and avoids forming 1/β, which can overflow for
subnormal β. The multiplication then supplies the quadrature weight β/N
for χzz. The batched transform costs O(B N log N) time and O(B N) storage.

## Independent check

[The pin](pin.py) enumerates all four occupation pairs, normalizes shifted
Boltzmann weights and traces S_z, S_z² and n↑ + n↓ − 2n↑n↓ separately.
It evaluates the Fourier integral analytically and emits JSON. The fixture
returns a fermionic Green function and PySCF's `fci.spin_op.local_spin`
returns a CI expectation of S². Neither supplies this thermal response.

The regression runs the pin in a separate process for U = 0 and 2 eV,
β = 0.125, 0.5, 1, 4, 16 and 64 eV⁻¹, and N = 17. It requires finite
outputs, absolute error at most 10⁻¹² eV⁻¹ for every complex mode and
10⁻¹³ for the normalized sum, χzz(0)/β and m², with zero relative tolerance.
Dropping the static column must miss V by more than 0.1 in every case.
At U = 0, β = 10⁻³¹⁰ eV⁻¹ and N = 1, a separate test requires a finite
sum of exactly 1/8 and checks all three outputs against the trace.
