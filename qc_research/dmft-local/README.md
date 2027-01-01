# Weighted local Green function trace

This CPU research check compares the full orbital trace at zero self-energy
with a sum of free band poles. Run from the checkout root in Bash with the
interpreter already configured for the research track.

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/dmft-local/pin_dmft_local.py
bash qc_research/check.sh dmft-local
```

The first command using Python prints one JSON record. Each pair in
`trace_per_eV` contains the real and imaginary parts in frequency order.
The tests call the same [pole sum](pin_dmft_local.py) directly.

## Observable and independent reference

[Projected silicon](../fixtures/projected.npz) supplies eight Hermitian
matrices `h` in eV, four original energies per k point in `bands_ha`, and
64 complex Matsubara arguments `z` in eV. Each argument already includes
the chemical potential. The artificial multiplicities
`[8, 1, 2, 3, 4, 5, 6, 0]` exercise normalization and a zero weight.
They sum to 29 and replace the uniform mesh weights for this check only.

The [CPU routine](../fixtures/dmft/dmft.py) `local_matrix(z, h, weights, sigma)`
normalizes the raw weights, inverts the matrices at each frequency and
averages over k. The test sets `sigma` to zero and traces the first return
value over both orbital axes.

For the square unitary rotation used by `wannier_h`,
$H_k = U_k^\dagger\operatorname{diag}(\epsilon_{kb})U_k$.
Cyclicity of the full trace cancels the rotation in the resolvent, giving

$$
T(z) = \frac{1}{\sum_k m_k}
       \sum_k m_k \sum_b \frac{1}{z - \epsilon_{kb}},
\qquad \epsilon_{kb} = 27.211386\,\mathrm{eV}\times
                       \mathrm{bands\_ha}[k,b].
$$

The conversion and absolute tolerance follow the uniform check in
[the fixture generator](../fixtures/project.py#L33-L41). The reference
uses only the spectrum, frequencies and integer multiplicities. It counts
degenerate bands individually with no orbital average or spin factor.
It reads neither stored Green functions nor bath data. For F frequencies,
K points and N bands, the sum costs O(FKN) operations with O(BKN) temporary
storage for a block of B frequencies. The dense inversions cost O(FKN³).

## Acceptance and limits

- A single zero-energy level at z = i eV must give −i eV⁻¹ within
  1e−13 eV⁻¹.
- Both the original weights and three times those weights must reproduce
  all 64 finite complex pins within 1e−10 eV⁻¹ absolute, with zero relative
  tolerance. The negative control gives only the dense calculation uniform
  weights and requires the same comparison to reject its trace.
- The trace cannot establish individual matrix elements or the orbital
  gauge. This check excludes the inverse Weiss field, interacting
  self-energies, impurity solvers and self-consistency.
