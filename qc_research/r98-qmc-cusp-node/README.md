# Electron-pair cusps and the exchange node

Run from the checkout root with the local research environment available.

```bash
source <(grep '^py=' qc_research/check.sh)
"$py" -B qc_research/r98-qmc-cusp-node/pin.py
bash qc_research/check.sh r98-qmc-cusp-node
```

The first command after interpreter selection prints a single JSON object
with 16 exact radial rows. The tests evaluate each row along both directions
of the unit vector (2, 3, 6)/7. This CPU check describes a local pair in
three dimensions. It omits center-of-mass motion, other particles and
sampling. The amplitudes need no global normalization.

## Why the slopes differ

In atomic units let **d** = **r**₁ − **r**₂, r = |**d**| and F = 1 + ar.
Use ψ = Pℓ F with P₀ = 1 for opposite spin and P₁ = dₓ for same spin.
Exchange reverses **d**, so the amplitudes are even and odd respectively.
The same-spin state vanishes throughout the plane dₓ = 0.

Both electron Laplacians act as Δ on **d**, hence the kinetic operator
−(Δ₁ + Δ₂)/2 becomes −Δ. The independent oracle in [pin.py](pin.py)
uses ΔPℓ = 0 and **d** · ∇Pℓ = ℓPℓ to obtain

```text
Δ(Pℓ F) = Pℓ [F″ + 2(ℓ + 1) F′/r]
rK = −2(ℓ + 1)a / (1 + ar)
E  = K + 1/r = (c + ar) / [r(1 + ar)]
c  = 1 − 2(ℓ + 1)a
```

The pole cancels at a = 1/2 for opposite spin and 1/4 for same spin.
Then E approaches a hartree. At r = 2⁻²⁰ bohr the exact energies are
1048576/2097153 and 1048576/4194305 hartree respectively. Swapping the
slopes leaves residues of +1/2 and −1. The oracle uses Python's
`fractions.Fraction` throughout and writes rationals as strings.

## Cartesian check

In [test_cusp_node.py](test_cusp_node.py), `pair(d, slope, same_spin=...)`
returns (ψ, K, E) for a displacement in bohr and a slope in inverse bohr.
Both energies are in hartree and both are `None` at coincidence or a node.
For each nonzero off-node point, the CPU sums the three Cartesian terms

```text
∂ᵢᵢψ = Pℓ a (1 − dᵢ²/r²)/r + 2 (∂ᵢPℓ) a dᵢ/r
```

and divides the negative trace by ψ before adding 1/r. Only the x term
for same spin has ∂ᵢPℓ = 1. Work and storage per point are constant.

The tests use r = 2⁻⁴, 2⁻¹⁰, 2⁻¹⁶ and 2⁻²⁰ bohr. Absolute errors in rK
and rE must stay within 5e-14. For cancelling slopes, E must agree within
5e-9 hartree despite subtraction of terms of order 1/r, and must be less
than 3e-7 hartree from its limit at the smallest radius. There the swapped
slopes must give rE within 1e-6 of the signed residues and |rE| > 0.4.
